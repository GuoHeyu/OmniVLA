import tobii_research as tr
import time, pprint
import queue

# saved data...
data_bf_size = 0 # inf
q_waitout = 2
gaza_data_q = queue.Queue(maxsize=data_bf_size)
eye_openness_data_q = queue.Queue(maxsize=data_bf_size)
eye_image_data_q = queue.Queue(maxsize=data_bf_size)

# callback function to process gaze data from eye tracker
# This runs async in a separate thread
def gaze_data_callback(gaze_data):
    global gaza_data_q

    gaza_data_q.put(gaze_data, timeout=q_waitout)

    # Print gaze points of left and right eye
    # print(gaze_data)
    # print("Left eye: ({gaze_left_eye}) \t Right eye: ({gaze_right_eye})".format(
    #     gaze_left_eye=gaze_data['left_gaze_point_on_display_area'],
    #     gaze_right_eye=gaze_data['right_gaze_point_on_display_area']))



def eye_openness_data_callback(eye_openness_data):
    global eye_openness_data_q
    eye_openness_data_q.put(eye_openness_data, timeout=q_waitout)

def eye_image_callback(eye_image_data):
    global eye_image_data_q
    # print(eye_image_data['system_time_stamp'], eye_image_data["image_data"][:10])
    eye_image_data_q.put(eye_image_data, timeout=q_waitout)


# Get hardware eye tracker object.
def get_eye_tracker():
    eye_trackers = tr.find_all_eyetrackers()
    
    assert(len(eye_trackers) > 0), "No eye tracker found!"

    eye_tracker = eye_trackers[0]  # Use the first eye tracker found

    print("Address: " + eye_tracker.address)
    print("Model: " + eye_tracker.model)
    print("Name (It's OK if this is empty): " + eye_tracker.device_name)
    print("Serial number: " + eye_tracker.serial_number)
        
    return eye_tracker


class EyeTrackerTobiiFusion():
    '''Provides properties for the eye tracker.
    
    EyeTracker objects are either created from an address or returned in a tuple from @ref find_all_eyetrackers.
    '''
    
    def __init__(self):
        self.eye_tracker = get_eye_tracker()

        # while True:
        #     system_time_stamp = tr.get_system_time_stamp()
        #     readable_time = time.perf_counter()
        #     print("System time stamp: {}".format(system_time_stamp))
        #     print("Readable time: {}".format(readable_time))
        #     self.time_offset = readable_time - system_time_stamp / 1e6
        #     print("Time offset: {}".format(self.time_offset))
        #     time.sleep(1)
        tr_t_stamp = tr.get_system_time_stamp()
        python_time = time.perf_counter()
        print("Time offset: {}".format(tr_t_stamp/1e6-python_time))

        self.subscribe_to_data()

    # unsubcribe before deleting the object
    # Must ubsubscribe, otherwise the callback will stop the process from ending.
    def __del__(self):
        self.unsubscribe_from_data()


    def subscribe_to_data(self):
        # Subscribe to eye tracking data. This will start the stream of gaze samples from the eye tracker.
        self.eye_tracker.subscribe_to(tr.EYETRACKER_GAZE_DATA, gaze_data_callback, as_dictionary = True)
        self.eye_tracker.subscribe_to(tr.EYETRACKER_EYE_OPENNESS_DATA, eye_openness_data_callback)
        self.eye_tracker.subscribe_to(tr.EYETRACKER_EYE_IMAGES, eye_image_callback, as_dictionary=True)


    def unsubscribe_from_data(self):
        # Unsubscribe from eye tracking data. This will stop the stream of gaze samples from the eye tracker.
        self.eye_tracker.unsubscribe_from(tr.EYETRACKER_GAZE_DATA, gaze_data_callback)
        self.eye_tracker.unsubscribe_from(tr.EYETRACKER_EYE_OPENNESS_DATA, eye_openness_data_callback)
        self.eye_tracker.unsubscribe_from(tr.EYETRACKER_EYE_IMAGES, eye_image_callback)

    # return a dictionary of gaze data
    def get_gaze_data(self):
        # flush all data in the queue except one
        # then return the last one
        lag = gaza_data_q.qsize()
        # print("lagging = {}".format(lag))
        while lag > 1:
            gaza_data_q.get(timeout=q_waitout)
            lag -= 1
        return gaza_data_q.get(timeout=q_waitout)

    def get_gaze_data_list(self):
        gaze_data_list = []
        data_num = max(gaza_data_q.qsize(), 1)
        for _ in range(data_num):
            gaze_data = gaza_data_q.get(timeout=q_waitout) # This should not be blocked, otherwise radar fps is too low.
            gaze_data_list.append(gaze_data)
        return gaze_data_list

    
    # returns a object of EyeOpenessData (why inconsistent with get_gaze_data...)
    def get_eye_openness_data(self):
        # flush all data in the queue except one
        # then return the last one
        # this is to avoid the lagging of data
        lag = eye_openness_data_q.qsize()
        while lag > 1:
            eye_openness_data_q.get(timeout=q_waitout)
            lag -= 1
        return eye_openness_data_q.get(timeout=q_waitout).__dict__

    def get_eye_openness_data_list(self):
        eye_opennesss_list = []
        data_num = max(eye_openness_data_q.qsize(), 1)
        for _ in range(data_num):
            eye_opennesss = eye_openness_data_q.get(timeout=q_waitout)
            eye_opennesss_list.append(eye_opennesss.__dict__)
        return eye_opennesss_list

    # return a dictionary of eye image data
    # This data updates in low frequency, so should not wait for this one.
    def get_eye_image_data(self):
        # flush all data in the queue except one
        # then return the last one
        lag = eye_image_data_q.qsize()
        if lag == 0:
            return None
        # print("lagging = {}".format(lag))
        while lag > 1:
            eye_image_data_q.get(timeout=q_waitout)
            lag -= 1
        return eye_image_data_q.get(timeout=q_waitout)

    def get_display_area(self):
        return self.eye_tracker.get_display_area().__dict__

    def get_data_bundle(self):
        pass
        # return {
        #     "gaze": self.get_gaze_data(),  # dictionary of gaze data
        #     "eye_openess": self.get_eye_openness_data(),  # dictionary of eye openess data
        #     "image": self.get_eye_image_data()  # image data
        # }
        # return {
        #     "gaze": self.get_gaze_data(),  # dictionary of gaze data
        #     "eye_openess": self.get_eye_openness_data(),  # dictionary of eye openess data
        # }
    


## Testing and example code
if __name__ == "__main__":
    eye_tracker = EyeTrackerTobiiFusion()
    
    
    time.sleep(.1)
    for _ in range(10):
        gaze = eye_tracker.get_gaze_data()
        print(gaze)
        eye_open = eye_tracker.get_eye_openness_data()
        print(eye_open)
        eye_image = eye_tracker.get_eye_image_data()
        time.sleep(.1)
        print(eye_tracker.get_display_area())
    # while True:
    #     # time.sleep(1)
    #     print("test 1,2,3,4,5,6,7")

    del eye_tracker
