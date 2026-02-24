# flash/main.py: for 6-microphone array
from Maix import MIC_ARRAY as mic
import lcd,time
import math
import sys

lcd.init()
mic.init(i2s_d0=23, i2s_d1=22, i2s_d2=21, i2s_d3=20, i2s_ws=19, i2s_sclk=18, sk9822_dat=24, sk9822_clk=25)#可自定义配置 IO

def get_mic_dir():
    imga = mic.get_map()    # 获取声音源分布图像
    imgc = imga.to_rainbow(1)         # false color
    
    # Convert image to bytes for COM port transmission
    img_bytes = imgc.to_bytes()
    
    b = mic.get_dir(imga)   # 计算、获取声源方向
    a = mic.set_led(b,(0,0,255))# 配置 RGB LED 颜色值
    return img_bytes #返回列表和图像字节数据

while True:
    image_data = get_mic_dir()
    # Send image size first, then image bytes
    print("IMG_START:{}".format(len(image_data)))  # Signal start and size
    sys.stdout.buffer.write(image_data)    # Send raw bytes
    print("IMG_END")  # Signal end
    time.sleep_ms(10)