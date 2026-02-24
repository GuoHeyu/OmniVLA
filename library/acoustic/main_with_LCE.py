from Maix import MIC_ARRAY as mic
import lcd,time
import math
import sys

lcd.init()
mic.init(i2s_d0=23, i2s_d1=22, i2s_d2=21, i2s_d3=20, i2s_ws=19, i2s_sclk=18, sk9822_dat=24, sk9822_clk=25)#可自定义配置 IO

def get_mic_dir():
    AngleX=0
    AngleY=0
    AngleR=0
    Angle=0
    AngleAddPi=0
    mic_list=[]
    imga = mic.get_map()    # 获取声音源分布图像
    # imgb = imga.resize(160, 160)
    imgc = imga.to_rainbow(1)         # false color
    
    # Convert image to bytes for COM port transmission
    img_bytes = imgc.to_bytes()
    
    lcd.display(imgc)                 # keep LCD working
    b = mic.get_dir(imga)   # 计算、获取声源方向
    for i in range(len(b)):
        if b[i]>=2:
            AngleX+= b[i]*math.sin(i*math.pi/6)
            AngleY+= b[i]*math.cos(i*math.pi/6)
    AngleX=round(AngleX,6) #计算坐标转换值
    AngleY=round(AngleY,6)
    if AngleY<0:AngleAddPi=180
    if AngleX<0 and AngleY > 0:AngleAddPi=360
    if AngleX!=0 or AngleY!=0: #参数修正
        if AngleY==0:
            Angle=90 if AngleX>0 else 270 #填补X轴角度
        else:
            Angle=AngleAddPi+round(math.degrees(math.atan(AngleX/AngleY)),4) #计算角度
        AngleR=round(math.sqrt(AngleY*AngleY+AngleX*AngleX),4) #计算强度
        mic_list.append(AngleX)
        mic_list.append(AngleY)
        mic_list.append(AngleR)
        mic_list.append(Angle)
    a = mic.set_led(b,(0,0,255))# 配置 RGB LED 颜色值
    return mic_list, img_bytes #返回列表和图像字节数据

while True:
    mic_data, image_data = get_mic_dir()
    print(mic_data)  # Print mic data as before
    
    # Send image size first, then image bytes
    print("IMG_START:{}".format(len(image_data)))  # Signal start and size
    sys.stdout.buffer.write(image_data)    # Send raw bytes
    print("IMG_END")  # Signal end
    
    time.sleep_ms(10)