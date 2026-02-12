import rclpy
import cv2
import os
import time
import numpy as np
from rclpy.node import Node
from rclpy.node import Node
from std_msgs.msg import Int32, Int32MultiArray, String
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, CompressedImage
from pyzbar.pyzbar import decode
from ai_msgs.msg import PerceptionTargets 
from origincar_msg.msg import Sign
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSDurabilityPolicy
from openai import OpenAI
import base64
from threading import Lock
import copy
import dashscope

class Transimage(Node):
    def __init__(self, name):
        super().__init__(name)
        self.get_logger().info("Start trans image!")

        qos_profile = QoSProfile(depth=10, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL, reliability=QoSReliabilityPolicy.RELIABLE)
        fast_qos = QoSProfile(depth=1, reliability=QoSReliabilityPolicy.BEST_EFFORT)
        # 话题发布
        self.car_sign_pub = self.create_publisher(Sign, '/sign_switch', 10)
        self.upper_cmd_pub = self.create_publisher(Int32, '/sign4return', qos_profile)
        self.pic2text_pub = self.create_publisher(String, '/pic2text', 10)
        self.QR_data_pub = self.create_publisher(String, '/QR_data', 10)
        self.image_pub = self.create_publisher(CompressedImage, "/output_topic", 1)
        
        # 订阅者
        self.image_raw_sub = self.create_subscription(CompressedImage, "/image", self.image_tran_callback, fast_qos)  
        self.upper_cmd_sub = self.create_subscription(Int32, "/sign4return", self.upper_cmd_callback, 10) 
        self.dnn_sub = self.create_subscription(PerceptionTargets, 'hobot_dnn_detection', self.dnn_callback, fast_qos)  

        self.img_id = 8200

        self.bridge = CvBridge()
        self.lock = Lock()

        self.pic = None
        self.dnn = None
        self.image_path = '/userdata/dev_ws/src/hunt/pic2text.jpg'
        self.image_path_dnn = '/userdata/dev_ws/src/hunt/hunt/dnn'

        # self.client = OpenAI(
        #     # 若没有配置环境变量，请用阿里云百炼API Key将下行替换为：api_key="sk-xxx",
        #     api_key='sk-141bb3b58dc145609feb650b9d434bb7',
        #     base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
        # )
        self.string = String()

        self.car_sign = Sign()
        self.car_sign.sign_data = 0
        self.car_sign_pub.publish(self.car_sign)

        self.upper_cmd = Int32()
        self.upper_cmd.data = 5

        self.QR_data = String()

    def upper_cmd_callback(self, msg):
        with self.lock:
            pic_temp = copy.deepcopy(self.pic)
        if msg.data == 0:
            with self.lock:
                self.upper_cmd.data = 0
            self.car_sign.sign_data = 1
            self.car_sign_pub.publish(self.car_sign)
            self.string.data = ''
            self.pic2text_pub.publish(self.string)
            self.QR_data.data = ''
            self.QR_data_pub.publish(self.QR_data)
        elif msg.data == 8:
            # self.upper_cmd.data = 8
            t1 = time.time()
            img = self.bridge.compressed_imgmsg_to_cv2(pic_temp, "bgr8")
            cv2.imwrite(self.image_path, img)
            image_path = f"file://{self.image_path}"
            # with open(self.image_path, "rb") as image_file:
            #     base64_image = base64.b64encode(image_file.read()).decode("utf-8")
            # _, encoded_image = cv2.imencode('.jpg', img)

            # 对字节流进行Base64编码
            # base64_image = base64.b64encode(encoded_image).decode("utf-8")


            messages = [
                    {'role': 'system', 'content': 'You are a helpful assistant.'},
                    {'role': 'user', 'content': [
                        {'image': image_path},
                        {'text': '请简要描述一下画面中医院场景的状态，不需要描述白色背景等（100字以内）'}
                    ]}
                ]

            t2 = time.time()

            response = dashscope.MultiModalConversation.call(
                # 若没有配置环境变量， 请用百炼API Key将下行替换为： api_key ="sk-xxx"
                api_key='sk-141bb3b58dc145609feb650b9d434bb7',
                model='qwen-vl-plus',
                messages=messages
            )

            t3 = time.time()

            # print(response.output.choices[0].message.content[0]["text"])
            self.get_logger().info(f'图生文 保存图 {t2 - t1}s API {t3 - t2}s')   
            self.string.data = response.output.choices[0].message.content[0]["text"]
            self.pic2text_pub.publish(self.string)
    

            
        elif msg.data == 10:
            img = self.bridge.compressed_imgmsg_to_cv2(pic_temp, "bgr8")
            cv2.imwrite(f'PIC/{self.img_id}.jpg', img)
            self.img_id += 1
        elif msg.data == 11:
            # 转换ROS图像为OpenCV格式
            cv_image = self.bridge.compressed_imgmsg_to_cv2(pic_temp, desired_encoding="bgr8")

            grid_spacing = 10
            # 获取图像尺寸
            height, width, _ = cv_image.shape
            processed_image = cv_image.copy()
            
            # 确定线条颜色
            color = (255, 0, 0)  # 支持黑白两色
            
            # 添加水平线
            for y in range(0, height, grid_spacing):
                cv2.line(processed_image, (0, y), (width, y), color, thickness=1)
            
            # 添加垂直线
            for x in range(0, width, grid_spacing):
                cv2.line(processed_image, (x, 0), (x, height), color, thickness=1)
            
    
            # 转换回ROS图像消息并发布
            ros_image = self.bridge.cv2_to_compressed_imgmsg(processed_image)

            self.image_pub.publish(ros_image)

        """0 信号连接正常 - 任务一"""
        """1 待机状态"""
        """4 二维码检测完毕"""
        """5 C区进行遥测 - 任务二"""
        """6 C区出口结束遥测 - 任务三"""
        """7 图生文"""
        """-1 重置里程计"""
        
    def image_tran_callback(self, msg):
        # self.get_logger().info('1')
        with self.lock:
            self.pic = msg
        # img = self.bridge.compressed_imgmsg_to_cv2(self.pic, "bgr8")
        
        # if self.dnn is not None:
        #     for target in self.dnn.targets:
        #         if target.rois[0].type == 'obstacle':
        #             left = target.rois[0].rect.x_offset
        #             right = left + target.rois[0].rect.width
        #             upper = target.rois[0].rect.y_offset
        #             lower = upper + target.rois[0].rect.height
        #             cv2.rectangle(img, (left, upper), (right, lower), (0, 0, 255), 2)      

   
        #     cv2.imwrite(f'{self.image_path_dnn}/{self.img_id}.jpg', img)
        #     self.img_id += 1
        #     self.get_logger().info('成功保存：%d.jpg'%self.img_id)

        


        
            

    def dnn_callback(self, msg):
        # self.dnn = msg
        with self.lock:
            pic_temp = copy.deepcopy(self.pic)
        if self.upper_cmd.data == 0:
          for target in msg.targets:
            # print("Traget \033[0;32;40m%d\033[0m: "%num, end="")
            # print("Type: %s, x_offset=%d, y_offset=%d, height=%d, width=%d, conf=%.2f"%(target.rois[0].type, 
            # target.rois[0].rect.x_offset,
            # target.rois[0].rect.y_offset,
            # target.rois[0].rect.height,
            # target.rois[0].rect.width,
            # target.rois[0].confidence))
            if target.rois[0].type == 'QR':
                if target.rois[0].rect.height >= 35:
                    left = target.rois[0].rect.x_offset
                    right = left + target.rois[0].rect.width
                    upper = target.rois[0].rect.y_offset
                    lower = upper + target.rois[0].rect.height
                    qr_image = self.bridge.compressed_imgmsg_to_cv2(pic_temp, "bgr8")[upper:lower, left:right]
                    # cv2.imwrite(self.image_path, qr_image)
                    self.Read_Decode_Pic(qr_image)
                    # self.get_logger().info('识别到二维码')      
        
				

    def Read_Decode_Pic(self, image):
        # 遍历解码
        for code in decode(image):
            # print("条形码/二维码：", code)
            data = code.data.decode('utf-8')
            self.get_logger().info("条形码/二维码数据：%s"%data)  # 解码数据
            self.QR_data.data = data
            self.QR_data_pub.publish(self.QR_data)
            if int(data) % 2 == 0: # 逆时针
                self.car_sign.sign_data = 4
                self.car_sign_pub.publish(self.car_sign)
                self.upper_cmd.data = 5
                self.upper_cmd_pub.publish(self.upper_cmd)
            else: # 顺时针
                # 上位机显示
                self.car_sign.sign_data = 3
                self.car_sign_pub.publish(self.car_sign)
                # # 让小车停下来
                self.upper_cmd.data = 5
                self.upper_cmd_pub.publish(self.upper_cmd)
                # self.get_logger().info("条形码/二维码数据：%d"%self.upper_cmd.data)  # 解码数据

def main(args=None):
    rclpy.init(args=args)
    trans_image = Transimage('trans_image')
    rclpy.spin(trans_image)
    trans_image.destroy_node()
    rclpy.shutdown()
