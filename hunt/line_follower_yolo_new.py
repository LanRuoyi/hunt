import rclpy
import cv2
import os
import time
import numpy as np
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import Int32, String, Int32MultiArray
from cv_bridge import CvBridge
from ai_msgs.msg import PerceptionTargets 
from hunt.car_state import CarState
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSDurabilityPolicy
from nav_msgs.msg import Odometry
import math
from threading import Lock
from rclpy.executors import MultiThreadedExecutor


class Follower(Node):
    def __init__(self, name):
        super().__init__(name)
        self.get_logger().info("Start line follower!!")

        # 创建QoS策略
        qos_profile = QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL, reliability=QoSReliabilityPolicy.RELIABLE)
        fast_qos = QoSProfile(depth=1, reliability=QoSReliabilityPolicy.BEST_EFFORT)

        # 话题发布
        self.cmd_vel_pub = self.create_publisher(Twist, 'cmd_vel', qos_profile)
        
        # 上位机命令订阅者（消息类型、话题名、订阅者回调函数、队列长度）
        self.upper_cmd_sub = self.create_subscription(Int32, "/sign4return", self.upper_cmd_callback, 10) 
        self.dnn_sub = self.create_subscription(PerceptionTargets, 'hobot_dnn_detection', self.dnn_callback, fast_qos) 
        self.mode_sub = self.create_subscription(Int32MultiArray, '/mode', self.mode_callback, 10) 
        # self.odom_sub = self.create_subscription(Odometry, "/odom_combined", self.odom_callback, fast_qos) 
        
        #话题romsg
        self.upper_cmd = 1  # 1 待机状态
        self.twist = Twist()

        # 线速度
        self.line_vel = 1.0 # 默认速度
        
        self.mode = [0, 0]

        # 避障参数
        self.car_state = CarState()
        self.record_angle = []
        self.record_len = -1
        self.recover_count = 0
        self.addition_decrease = 0
        self.obstacle_vs_road_dir = -2
        self.closest_obstacle_mid = 320

        # 宏变量
        self.width = 640
        self.hight = 480
        self.half_width = 320
        self.half_hight = 240
        self.warning_height = 80
        self.warning_bottom_y_lower = 265
        self.danger_bottom_y_lower = 280
        self.OvsC_rate = 3 / 5
        self.try_follow_lower = 5
        self.recover_count_lower = 6
        


    def upper_cmd_callback(self, msg):
        self.upper_cmd = msg.data
        self.get_logger().info("upper_cmd:%d"%self.upper_cmd)
        """0 信号连接正常 - 任务一"""
        """1 待机状态"""
        """4 二维码检测完毕"""
        """5 C区进行遥测 - 任务二"""
        """6 C区出口结束遥测 - 任务三"""
        """-1 重置里程计"""

    def mode_callback(self, msg):
        self.mode = msg.data
        self.get_logger().info("mode:%d, %d"%(self.mode[0],self.mode[1]))

        # 每帧推理结果
    def dnn_callback(self, msg): 
        # 任务一 - 巡线 
        if self.upper_cmd == 0:
            if self.mode[0] == 0:
                self.follow_vs_avoid_task_one(msg.targets)
                # self.follow_vs_avoid_task(msg.targets)
            else:
                self.full_vel_task_one(msg.targets)
        # 任务一 - 完成
        elif self.upper_cmd == 5:
            self.twist.linear.x = 0.0
            self.twist.angular.z = 0.0
            self.cmd_vel_pub.publish(self.twist)
            self.upper_cmd = 1 # 待机状态
        # 任务三
        elif self.upper_cmd == 6:
            if self.mode[1] == 0:
                self.follow_vs_avoid_task_three(msg.targets)
            else:
                self.full_vel_task_three(msg.targets)
        else:
            pass


    def follow_vs_avoid_task_one(self, targets):
        road_list = []
        obstacle_list = []
        sum_error = 0
        sum_weight = 0
        
        angle = 0.0
        move_dir = 0 # 前进方向 0-直走 1-左转 -1-右转
        car_vs_road_dir = -2 # 0-中部 1-线的左侧 -1-线的右侧 -2-无法判断
        # obstacle_vs_road_dir = -2 # 1-线的左侧 -1线的右侧 -2-未判断
        obstacle_vs_car_dir = -2 # 1-线的左侧 -1线的右侧 -2-未判断

        judge_OvsR_dir = False # 是否要判断路和线的关系
        closest_obstacle = [self.half_width,0,0,0]
        closest_O_road = [self.half_width, 0]
        closest_C_road = [self.half_width, 0]
        QR = [self.half_width, 0]
        try_follow = False

        for target in targets:
            # target.rois[0].rect.x_offset,
            # target.rois[0].rect.y_offset,
            # target.rois[0].rect.height,
            # target.rois[0].rect.width,
            if target.rois[0].type == 'road':
                center_x = target.rois[0].rect.x_offset + target.rois[0].rect.width / 2
                center_y = target.rois[0].rect.y_offset + target.rois[0].rect.height / 2
                if self.car_state.check_state("recover"):
                    if self.car_state.avoid_dir == 1:
                        if center_x < 300:
                            # self.get_logger().info(f"road {center_x} {center_y}")
                            continue
                road_list.append([center_x, center_y])
                if center_y > closest_C_road[1]:
                    closest_C_road[0], closest_C_road[1] = center_x, center_y
                    
            elif target.rois[0].type == 'obstacle':
                # self.get_logger().info("高度H:%d   安全距离x:%d"%(height,320-target.rois[0].rect.x_offset-target.rois[0].rect.width))
                obstacle_bottom_y = target.rois[0].rect.y_offset + target.rois[0].rect.height
                if obstacle_bottom_y >= self.warning_bottom_y_lower:
                    if self.car_state.check_state("follow"):
                        self.car_state.set_state("warning")            
                   
                if (target.rois[0].rect.y_offset + target.rois[0].rect.height) >= (closest_obstacle[1] + closest_obstacle[2]):
                    closest_obstacle[0] = target.rois[0].rect.x_offset
                    closest_obstacle[1] = target.rois[0].rect.y_offset
                    closest_obstacle[2] = target.rois[0].rect.height
                    closest_obstacle[3] = target.rois[0].rect.width

            elif target.rois[0].type == 'QR':
                    QR = target.rois[0].rect.x_offset + target.rois[0].rect.width / 2, target.rois[0].rect.height
                # self.get_logger().info('识别到二维码')

                
        # closest_obstacle[0] 左上角 横坐标
        # closest_obstacle[1] 左上角 纵坐标
        # closest_obstacle[2] height
        # closest_obstacle[3] width
        closest_obstacle_bottom_y = closest_obstacle[1] + closest_obstacle[2]
        self.closest_obstacle_mid = closest_obstacle[0] + closest_obstacle[3] / 2
        # if self.car_state.judge_danger(closest_obstacle):
        #     self.get_logger().info("危险")
        # self.get_logger().info(f"障碍物底部位置{closest_obstacle_bottom_y} 高度{closest_obstacle[2]}")
        if self.car_state.check_state("warning"):
            # 判断小车相对于线的位置
            if closest_C_road[1] > 0:
                if closest_C_road[0] < self.half_width:
                    if (-0.85 * (closest_C_road[0] - self.half_width) + 240) >= closest_C_road[1]:
                        car_vs_road_dir = -1
                        # self.get_logger().info("车在线的右侧")
                    else:
                        car_vs_road_dir = 0
                        # self.get_logger().info("车在线的中部")
                elif closest_C_road[0] > self.half_width:
                    if (0.85 * (closest_C_road[0] - self.half_width) + 240) >= closest_C_road[1]:
                        car_vs_road_dir = 1
                        # self.get_logger().info("车在线的左侧")
                    else:
                        car_vs_road_dir = 0
                        # self.get_logger().info("车在线的中部")
                else:
                    car_vs_road_dir = 0
                    # self.get_logger().info("车在线的中部")
            else:
                car_vs_road_dir = -2
                # self.get_logger().info("无法判断车与线的关系")

            if car_vs_road_dir == 0:
                self.car_state.safe_dis_compensation = 0
            else:
                self.car_state.safe_dis_compensation = 20
            # 障碍物进入危险范围
            if closest_obstacle_bottom_y >= self.danger_bottom_y_lower and self.car_state.judge_danger(closest_obstacle, self.car_state.safe_dis_compensation):
                if closest_obstacle[2] > 0:
                    if (self.closest_obstacle_mid) >= self.half_width - 65:
                        obstacle_vs_car_dir = -1
                        # self.get_logger().info("障碍物在车的右侧")
                    else:
                        obstacle_vs_car_dir = 1
                        # self.get_logger().info("障碍物在车的左侧")
                else:
                    obstacle_vs_car_dir = -2
                # 判断避障方向
                move_dir = self.car_state.get_avoid_dir(car_vs_road_dir, self.obstacle_vs_road_dir, obstacle_vs_car_dir)
                self.record_len = -1
                self.record_angle.clear()
                self.addition_decrease = 0
                self.car_state.set_state("danger")
                self.car_state.avoid_dir = move_dir
                self.car_state.avoid_factor = 1.0 + (closest_obstacle_bottom_y - self.danger_bottom_y_lower) * 0.05
                self.get_logger().info(f"补偿 {self.car_state.safe_dis_compensation}")
                self.get_logger().info(f"系数 {(1.0 + (closest_obstacle_bottom_y - self.danger_bottom_y_lower) * 0.05)}")
                self.get_logger().info(f"避障方向 {move_dir}")
                self.get_logger().info(f"底部位置 {closest_obstacle_bottom_y}")
            elif closest_obstacle_bottom_y < self.warning_bottom_y_lower:
                self.car_state.set_state("follow")
        
        # =========================================================================          
        # 判断是否解除危机状态
        if self.car_state.check_state("danger"):
            self.recover_count = 0
            if closest_obstacle_bottom_y >= self.danger_bottom_y_lower - 5:  # note 正确的是 >
                # self.get_logger().info("最近距离：%d"%closest_obstacle_bottom_y)
                if not self.car_state.judge_danger(closest_obstacle, self.car_state.safe_dis_compensation):
                    self.car_state.set_state("recover")
            else: 
                self.car_state.set_state("recover")
                # self.car_state.set_state("follow")
        # =========================================================================
        # 状态转移
        if self.car_state.check_state("recover"):
            # 判断小车相对于线的位置
            if closest_C_road[1] > 0:
                if closest_C_road[0] < self.half_width:
                    if (-0.85 * (closest_C_road[0] - self.half_width) + 240) >= closest_C_road[1]:
                        car_vs_road_dir = -1
                        # self.get_logger().info("车在线的右侧")
                    else:
                        car_vs_road_dir = 0
                        # self.get_logger().info("车在线的中部")
                elif closest_C_road[0] > self.half_width:
                    if (0.85 * (closest_C_road[0] - self.half_width) + 240) >= closest_C_road[1]:
                        car_vs_road_dir = 1
                        # self.get_logger().info("车在线的左侧")
                    else:
                        car_vs_road_dir = 0
                        # self.get_logger().info("车在线的中部")
                else:
                    car_vs_road_dir = 0
                    # self.get_logger().info("车在线的中部")
            else:
                car_vs_road_dir = -2
                # self.get_logger().info("无法判断车与线的关系")

            if car_vs_road_dir == 0:
                self.car_state.safe_dis_compensation = 0
            else:
                self.car_state.safe_dis_compensation = 20

            if closest_obstacle_bottom_y >= self.danger_bottom_y_lower and self.car_state.judge_danger(closest_obstacle, self.car_state.safe_dis_compensation):
                if closest_obstacle[2] > 0:
                    if (self.closest_obstacle_mid) >= self.half_width:
                        obstacle_vs_car_dir = -1
                        # self.get_logger().info("障碍物在车的右侧")
                    else:
                        obstacle_vs_car_dir = 1
                        # self.get_logger().info("障碍物在车的左侧")
                else:
                    obstacle_vs_car_dir = -2
                # 判断避障方向
                move_dir = self.car_state.get_avoid_dir(car_vs_road_dir, self.obstacle_vs_road_dir, obstacle_vs_car_dir)
                self.record_len = -1
                self.record_angle.clear()
                self.addition_decrease = 0
                self.car_state.set_state("danger")
                self.car_state.avoid_dir = move_dir
                self.car_state.avoid_factor = 1.0 + (closest_obstacle_bottom_y - self.danger_bottom_y_lower) * 0.05
                self.get_logger().info(f"补偿 {self.car_state.safe_dis_compensation}")
                self.get_logger().info(f"系数 {(1.0 + (closest_obstacle_bottom_y - self.danger_bottom_y_lower) * 0.05)}")
                self.get_logger().info(f"恢复时 避障方向 {move_dir}")
                self.get_logger().info(f"底部位置 {closest_obstacle_bottom_y}")
            else:
                # 能看到线
                if len(road_list) >= 2 or QR[1] > 25:
                    self.recover_count += 1
                    if self.recover_count >= self.try_follow_lower:
                        try_follow = True
                    if self.recover_count >= self.recover_count_lower:
                        self.car_state.set_state("follow")
                    # self.get_logger().info("see road %d"%self.recover_count)
                else:
                    self.addition_decrease += 1
                    self.recover_count = 0
        # 发布执行量
        if self.car_state.check_state("follow") or self.car_state.check_state("warning"):
            if QR[1] > 45 and QR[0] <= 580 and QR[0] >= 60:
                self.twist.linear.x = 0.0
                self.twist.angular.z = 0.0
                self.cmd_vel_pub.publish(self.twist)
            else:
                if QR[1] > 25:
                    road_list = [(QR[0], self.half_hight)]
                # 计算巡线执行量
                for center in road_list:
                    error_x = self.car_state.compute_error(self.half_width - center[0])
                    # 权重函数 
                    # one_weight = self.compute_weight(246 - center[1])
                    one_weight = self.car_state.compute_weight(self.half_hight - center[1])
                    sum_error += error_x * one_weight
                    sum_weight += one_weight
                if sum_weight > 0:
                    self.twist.linear.x = self.line_vel # 巡线默认速度
                    # 减少二维码动态模糊
                    if QR[1] > 25:
                        self.twist.linear.x = 0.2
                    error = float(sum_error / sum_weight)
                    angle = error * 0.5 * self.twist.linear.x
                    self.twist.angular.z = angle
                    self.cmd_vel_pub.publish(self.twist)
                else:
                    self.twist.linear.x = 0.0
                    self.twist.angular.z = 0.0
                    self.cmd_vel_pub.publish(self.twist)
        elif self.car_state.check_state("danger"):
            pix = self.car_state.avoid_aim_pix(self.car_state.avoid_dir, closest_obstacle, self.car_state.safe_dis_compensation)
            # self.get_logger().info(f"pix {pix}")
            angle = 8.0 * self.car_state.avoid_dir * self.car_state.horizon_pix2meters(closest_obstacle_bottom_y, pix)
            self.record_angle.append(angle)
            self.record_len += 1
            # self.get_logger().info("angle: %f"%angle)
            self.twist.linear.x = self.line_vel
            if QR[1] > 25:
                self.twist.linear.x = 0.2
            self.twist.angular.z = angle * 1.0 * self.twist.linear.x
            self.cmd_vel_pub.publish(self.twist)
        elif self.car_state.check_state("recover"):
            if try_follow:
                if QR[1] > 45 and QR[0] <= 580 and QR[0] >= 60:
                    self.twist.linear.x = 0.0
                    self.twist.angular.z = 0.0
                    self.cmd_vel_pub.publish(self.twist)
                else:
                    if QR[1] > 25:
                        road_list = [(QR[0], self.half_hight)]
                    # 计算巡线执行量
                    for center in road_list:
                        error_x = self.car_state.compute_error(self.half_width - center[0])
                        # 权重函数 
                        # one_weight = self.compute_weight(246 - center[1])
                        one_weight = self.car_state.compute_weight(self.half_hight - center[1])
                        sum_error += error_x * one_weight
                        sum_weight += one_weight
                    if sum_weight > 0:
                        self.twist.linear.x = self.line_vel # 巡线默认速度
                        # 减少二维码动态模糊
                        if QR[1] > 25:
                            self.twist.linear.x = 0.3
                        error = float(sum_error / sum_weight)
                        angle = error * 0.5 * self.twist.linear.x
                        self.twist.angular.z = angle
                        self.cmd_vel_pub.publish(self.twist)
                    else:
                        self.twist.linear.x = 0.0
                        self.twist.angular.z = 0.0
                        self.cmd_vel_pub.publish(self.twist)
            else:
                if self.record_len > -1:
                    # self.twist.linear.x = self.line_vel
                    self.twist.linear.x = 0.5
                    angle = -self.record_angle[self.record_len]
                    self.record_len -= 1
                    self.get_logger().info("recover angle: %f"%angle)
                else:
                    self.twist.linear.x = 0.3
                    # 回拐不够 继续拐
                    addition_factor = 2.4 - self.addition_decrease * 0.03
                    if addition_factor < 0.5:
                        addition_factor = 0.5
                    angle = -self.car_state.avoid_dir * 2.7
                    self.get_logger().info("recover2 angle: %f"%angle)
                self.twist.angular.z = angle * 1.0 * self.twist.linear.x
                self.cmd_vel_pub.publish(self.twist)
        elif self.car_state.check_state("stop"):
            self.twist.linear.x = 0.0
            self.twist.angular.z = 0.0
            self.cmd_vel_pub.publish(self.twist)



    def follow_vs_avoid_task_three(self, targets):
        road_list = []
        obstacle_list = []
        sum_error = 0
        sum_weight = 0
        
        angle = 0.0
        move_dir = 0 # 前进方向 0-直走 1-左转 -1-右转
        car_vs_road_dir = -2 # 0-中部 1-线的左侧 -1-线的右侧 -2-无法判断
        # obstacle_vs_road_dir = -2 # 1-线的左侧 -1线的右侧 -2-未判断
        obstacle_vs_car_dir = -2 # 1-线的左侧 -1线的右侧 -2-未判断

        judge_OvsR_dir = False # 是否要判断路和线的关系
        closest_obstacle = [self.half_width,0,0,0]
        P_center_x, P_center_y = self.half_width, 0
        closest_O_road = [self.half_width, 0]
        closest_C_road = [self.half_width, 0]
        try_follow = False

        for target in targets:
            # target.rois[0].rect.x_offset,
            # target.rois[0].rect.y_offset,
            # target.rois[0].rect.height,
            # target.rois[0].rect.width,
            if target.rois[0].type == 'road':
                center_x = target.rois[0].rect.x_offset + target.rois[0].rect.width / 2
                center_y = target.rois[0].rect.y_offset + target.rois[0].rect.height / 2
                if self.car_state.check_state("recover"):
                    if self.car_state.avoid_dir == 1:
                        if center_x < 300:
                            # self.get_logger().info(f"road {center_x} {center_y}")
                            continue
                road_list.append([center_x, center_y])
                if center_y > closest_C_road[1]:
                    closest_C_road[0], closest_C_road[1] = center_x, center_y
                    
            elif target.rois[0].type == 'obstacle':
                # self.get_logger().info("高度H:%d   安全距离x:%d"%(height,320-target.rois[0].rect.x_offset-target.rois[0].rect.width))
                obstacle_bottom_y = target.rois[0].rect.y_offset + target.rois[0].rect.height
                if obstacle_bottom_y >= self.warning_bottom_y_lower:
                    if self.car_state.check_state("follow"):
                        self.car_state.set_state("warning")            
                   
                if (target.rois[0].rect.y_offset + target.rois[0].rect.height) >= (closest_obstacle[1] + closest_obstacle[2]):
                    closest_obstacle[0] = target.rois[0].rect.x_offset
                    closest_obstacle[1] = target.rois[0].rect.y_offset
                    closest_obstacle[2] = target.rois[0].rect.height
                    closest_obstacle[3] = target.rois[0].rect.width

            elif target.rois[0].type == 'P':
                P_center_x = target.rois[0].rect.x_offset + target.rois[0].rect.width / 2
                P_center_y = target.rois[0].rect.y_offset + target.rois[0].rect.height / 2

                
        # closest_obstacle[0] 左上角 横坐标
        # closest_obstacle[1] 左上角 纵坐标
        # closest_obstacle[2] height
        # closest_obstacle[3] width
        closest_obstacle_bottom_y = closest_obstacle[1] + closest_obstacle[2]
        self.closest_obstacle_mid = closest_obstacle[0] + closest_obstacle[3] / 2
        # if self.car_state.judge_danger(closest_obstacle):
        #     self.get_logger().info("危险")
        # self.get_logger().info(f"障碍物底部位置{closest_obstacle_bottom_y} 高度{closest_obstacle[2]}")
        if self.car_state.check_state("warning"):
            # 判断小车相对于线的位置
            if closest_C_road[1] > 0:
                if closest_C_road[0] < self.half_width:
                    if (-0.85 * (closest_C_road[0] - self.half_width) + 240) >= closest_C_road[1]:
                        car_vs_road_dir = -1
                        # self.get_logger().info("车在线的右侧")
                    else:
                        car_vs_road_dir = 0
                        # self.get_logger().info("车在线的中部")
                elif closest_C_road[0] > self.half_width:
                    if (0.85 * (closest_C_road[0] - self.half_width) + 240) >= closest_C_road[1]:
                        car_vs_road_dir = 1
                        # self.get_logger().info("车在线的左侧")
                    else:
                        car_vs_road_dir = 0
                        # self.get_logger().info("车在线的中部")
                else:
                    car_vs_road_dir = 0
                    # self.get_logger().info("车在线的中部")
            else:
                car_vs_road_dir = -2
                # self.get_logger().info("无法判断车与线的关系")

            if car_vs_road_dir == 0:
                self.car_state.safe_dis_compensation = 0
            else:
                self.car_state.safe_dis_compensation = 20
            # 障碍物进入危险范围
            if closest_obstacle_bottom_y >= self.danger_bottom_y_lower and self.car_state.judge_danger(closest_obstacle, self.car_state.safe_dis_compensation):
                if closest_obstacle[2] > 0:
                    if (self.closest_obstacle_mid) >= self.half_width - 65:
                        obstacle_vs_car_dir = -1
                        # self.get_logger().info("障碍物在车的右侧")
                    else:
                        obstacle_vs_car_dir = 1
                        # self.get_logger().info("障碍物在车的左侧")
                else:
                    obstacle_vs_car_dir = -2
                # 判断避障方向
                move_dir = self.car_state.get_avoid_dir(car_vs_road_dir, self.obstacle_vs_road_dir, obstacle_vs_car_dir)
                self.record_len = -1
                self.record_angle.clear()
                self.addition_decrease = 0
                self.car_state.set_state("danger")
                self.car_state.avoid_dir = move_dir
                self.car_state.avoid_factor = 1.0 + (closest_obstacle_bottom_y - self.danger_bottom_y_lower) * 0.05
                self.get_logger().info(f"补偿 {self.car_state.safe_dis_compensation}")
                self.get_logger().info(f"系数 {(1.0 + (closest_obstacle_bottom_y - self.danger_bottom_y_lower) * 0.05)}")
                self.get_logger().info(f"避障方向 {move_dir}")
                self.get_logger().info(f"底部位置 {closest_obstacle_bottom_y}")
            elif closest_obstacle_bottom_y < self.warning_bottom_y_lower:
                self.car_state.set_state("follow")
        
        # =========================================================================          
        # 判断是否解除危机状态
        if self.car_state.check_state("danger"):
            self.recover_count = 0
            if closest_obstacle_bottom_y >= self.danger_bottom_y_lower - 5:  # note 正确的是 >
                # self.get_logger().info("最近距离：%d"%closest_obstacle_bottom_y)
                if not self.car_state.judge_danger(closest_obstacle, self.car_state.safe_dis_compensation):
                    self.car_state.set_state("recover")
            else: 
                self.car_state.set_state("recover")
                # self.car_state.set_state("follow")
        # =========================================================================
        # 状态转移
        if self.car_state.check_state("recover"):
            # 判断小车相对于线的位置
            if closest_C_road[1] > 0:
                if closest_C_road[0] < self.half_width:
                    if (-0.85 * (closest_C_road[0] - self.half_width) + 240) >= closest_C_road[1]:
                        car_vs_road_dir = -1
                        # self.get_logger().info("车在线的右侧")
                    else:
                        car_vs_road_dir = 0
                        # self.get_logger().info("车在线的中部")
                elif closest_C_road[0] > self.half_width:
                    if (0.85 * (closest_C_road[0] - self.half_width) + 240) >= closest_C_road[1]:
                        car_vs_road_dir = 1
                        # self.get_logger().info("车在线的左侧")
                    else:
                        car_vs_road_dir = 0
                        # self.get_logger().info("车在线的中部")
                else:
                    car_vs_road_dir = 0
                    # self.get_logger().info("车在线的中部")
            else:
                car_vs_road_dir = -2
                # self.get_logger().info("无法判断车与线的关系")

            if car_vs_road_dir == 0:
                self.car_state.safe_dis_compensation = 0
            else:
                self.car_state.safe_dis_compensation = 20

            if closest_obstacle_bottom_y >= self.danger_bottom_y_lower and self.car_state.judge_danger(closest_obstacle, self.car_state.safe_dis_compensation):
                if closest_obstacle[2] > 0:
                    if (self.closest_obstacle_mid) >= self.half_width:
                        obstacle_vs_car_dir = -1
                        # self.get_logger().info("障碍物在车的右侧")
                    else:
                        obstacle_vs_car_dir = 1
                        # self.get_logger().info("障碍物在车的左侧")
                else:
                    obstacle_vs_car_dir = -2
                # 判断避障方向
                move_dir = self.car_state.get_avoid_dir(car_vs_road_dir, self.obstacle_vs_road_dir, obstacle_vs_car_dir)
                self.record_len = -1
                self.record_angle.clear()
                self.addition_decrease = 0
                self.car_state.set_state("danger")
                self.car_state.avoid_dir = move_dir
                self.car_state.avoid_factor = 1.0 + (closest_obstacle_bottom_y - self.danger_bottom_y_lower) * 0.05
                self.get_logger().info(f"补偿 {self.car_state.safe_dis_compensation}")
                self.get_logger().info(f"系数 {(1.0 + (closest_obstacle_bottom_y - self.danger_bottom_y_lower) * 0.05)}")
                self.get_logger().info(f"恢复时 避障方向 {move_dir}")
                self.get_logger().info(f"底部位置 {closest_obstacle_bottom_y}")
            else:
                # 能看到线
                if len(road_list) >= 2 or (P_center_y < 370 and P_center_y > 0) :
                    self.recover_count += 1
                    if self.recover_count >= self.try_follow_lower:
                        try_follow = True
                    if self.recover_count >= self.recover_count_lower:
                        self.car_state.set_state("follow")
                    # self.get_logger().info("see road %d"%self.recover_count)
                else:
                    self.addition_decrease += 1
                    self.recover_count = 0
        # 发布执行量
        if self.car_state.check_state("follow") or self.car_state.check_state("warning"):
            if P_center_y > 360:
                self.twist.linear.x = 0.0
                self.twist.angular.z = 0.0
                self.cmd_vel_pub.publish(self.twist)
            else:
                if P_center_y > 0:
                    road_list = [(P_center_x, P_center_y)]
                # 计算巡线执行量
                for center in road_list:
                    error_x = self.car_state.compute_error(self.half_width - center[0])
                    # 权重函数 
                    # one_weight = self.compute_weight(246 - center[1])
                    one_weight = self.car_state.compute_weight(self.half_hight - center[1])
                    sum_error += error_x * one_weight
                    sum_weight += one_weight
                if sum_weight > 0:
                    self.twist.linear.x = self.line_vel # 巡线默认速度



                    error = float(sum_error / sum_weight)
                    angle = error * 0.5 * self.twist.linear.x
                    self.twist.angular.z = angle
                    self.cmd_vel_pub.publish(self.twist)
                else:
                    self.twist.linear.x = 0.0
                    self.twist.angular.z = 0.0
                    self.cmd_vel_pub.publish(self.twist)
        elif self.car_state.check_state("danger"):
            pix = self.car_state.avoid_aim_pix(self.car_state.avoid_dir, closest_obstacle, self.car_state.safe_dis_compensation)
            # self.get_logger().info(f"pix {pix}")
            angle = 8.0 * self.car_state.avoid_dir * self.car_state.horizon_pix2meters(closest_obstacle_bottom_y, pix)
            self.record_angle.append(angle)
            self.record_len += 1
            # self.get_logger().info("angle: %f"%angle)
            self.twist.linear.x = self.line_vel
            self.twist.angular.z = angle * 1.0 * self.twist.linear.x
            self.cmd_vel_pub.publish(self.twist)
        elif self.car_state.check_state("recover"):
            if try_follow:
                if P_center_y > 360:
                    self.twist.linear.x = 0.0
                    self.twist.angular.z = 0.0
                    self.cmd_vel_pub.publish(self.twist)
                else:
                    if P_center_y > 0:
                        road_list = [(P_center_x, P_center_y)]
                    # 计算巡线执行量
                    for center in road_list:
                        error_x = self.car_state.compute_error(self.half_width - center[0])
                        # 权重函数 
                        # one_weight = self.compute_weight(246 - center[1])
                        one_weight = self.car_state.compute_weight(self.half_hight - center[1])
                        sum_error += error_x * one_weight
                        sum_weight += one_weight
                    if sum_weight > 0:
                        self.twist.linear.x = self.line_vel # 巡线默认速度



                        error = float(sum_error / sum_weight)
                        angle = error * 0.5 * self.twist.linear.x
                        self.twist.angular.z = angle
                        self.cmd_vel_pub.publish(self.twist)
                    else:
                        self.twist.linear.x = 0.0
                        self.twist.angular.z = 0.0
                        self.cmd_vel_pub.publish(self.twist)
            else:
                if self.record_len > -1:
                    self.twist.linear.x = self.line_vel
                    angle = -self.record_angle[self.record_len]
                    self.record_len -= 1
                    self.get_logger().info("recover angle: %f"%angle)
                else:
                    self.twist.linear.x = 0.8
                    # 回拐不够 继续拐
                    addition_factor = 2.4 - self.addition_decrease * 0.03
                    if addition_factor < 0.5:
                        addition_factor = 0.5
                    angle = -self.car_state.avoid_dir * addition_factor
                    self.get_logger().info("recover2 angle: %f"%angle)
                self.twist.angular.z = angle * 1.0 * self.twist.linear.x
                self.cmd_vel_pub.publish(self.twist)
        elif self.car_state.check_state("stop"):
            self.twist.linear.x = 0.0
            self.twist.angular.z = 0.0
            self.cmd_vel_pub.publish(self.twist)
    
    def full_vel_task_one(self, targets):
        road_list = []
        obstacle_list = []
        sum_error = 0
        sum_weight = 0
        
        angle = 0.0
        move_dir = 0 # 前进方向 0-直走 1-左转 -1-右转
        car_vs_road_dir = -2 # 0-中部 1-线的左侧 -1-线的右侧 -2-无法判断
        # obstacle_vs_road_dir = -2 # 1-线的左侧 -1线的右侧 -2-未判断
        obstacle_vs_car_dir = -2 # 1-线的左侧 -1线的右侧 -2-未判断

        judge_OvsR_dir = False # 是否要判断路和线的关系
        closest_obstacle = [self.half_width,0,0,0]
        closest_O_road = [self.half_width, 0]
        closest_C_road = [self.half_width, 0]
        QR = [self.half_width, 0]
        try_follow = False

        for target in targets:
            # target.rois[0].rect.x_offset,
            # target.rois[0].rect.y_offset,
            # target.rois[0].rect.height,
            # target.rois[0].rect.width,
            if target.rois[0].type == 'road':
                center_x = target.rois[0].rect.x_offset + target.rois[0].rect.width / 2
                center_y = target.rois[0].rect.y_offset + target.rois[0].rect.height / 2
                road_list.append([center_x, center_y])
                if center_y > closest_C_road[1]:
                    closest_C_road[0], closest_C_road[1] = center_x, center_y
        

            elif target.rois[0].type == 'QR':
                    QR = target.rois[0].rect.x_offset + target.rois[0].rect.width / 2, target.rois[0].rect.height
                # self.get_logger().info('识别到二维码')
        # 发布执行量
        if self.car_state.check_state("follow"):
            if QR[1] > 45 and QR[0] <= 580 and QR[0] >= 60:
                self.twist.linear.x = 0.0
                self.twist.angular.z = 0.0
                self.cmd_vel_pub.publish(self.twist)
            else:
                if QR[1] > 25:
                    road_list = [(QR[0], self.half_hight)]
                # 计算巡线执行量
                for center in road_list:
                    error_x = self.car_state.compute_error(self.half_width - center[0])
                    # 权重函数 
                    # one_weight = self.compute_weight(246 - center[1])
                    one_weight = self.car_state.compute_weight(self.half_hight - center[1])
                    sum_error += error_x * one_weight
                    sum_weight += one_weight
                if sum_weight > 0:
                    self.twist.linear.x = 3.5 # 巡线默认速度
                    # 减少二维码动态模糊
                    if QR[1] > 25:
                        self.twist.linear.x = 0.6
                    error = float(sum_error / sum_weight)
                    angle = error * 0.5 * self.twist.linear.x
                    self.twist.angular.z = angle
                    self.cmd_vel_pub.publish(self.twist)
                else:
                    self.twist.linear.x = 0.0
                    self.twist.angular.z = 0.0
                    self.cmd_vel_pub.publish(self.twist)
        elif self.car_state.check_state("stop"):
            self.twist.linear.x = 0.0
            self.twist.angular.z = 0.0
            self.cmd_vel_pub.publish(self.twist)

    def full_vel_task_three(self, targets):
        road_list = []
        sum_error = 0
        sum_weight = 0
        
        angle = 0.0
        move_dir = 0 # 前进方向 0-直走 1-左转 -1-右转
        car_vs_road_dir = -2 # 0-中部 1-线的左侧 -1-线的右侧 -2-无法判断
        # obstacle_vs_road_dir = -2 # 1-线的左侧 -1线的右侧 -2-未判断
        obstacle_vs_car_dir = -2 # 1-线的左侧 -1线的右侧 -2-未判断

        judge_OvsR_dir = False # 是否要判断路和线的关系
        closest_obstacle = [self.half_width,0,0,0]
        P_center_x, P_center_y = self.half_width, 0
        closest_O_road = [self.half_width, 0]
        closest_C_road = [self.half_width, 0]
        try_follow = False

        for target in targets:
            # target.rois[0].rect.x_offset,
            # target.rois[0].rect.y_offset,
            # target.rois[0].rect.height,
            # target.rois[0].rect.width,
            if target.rois[0].type == 'road':
                center_x = target.rois[0].rect.x_offset + target.rois[0].rect.width / 2
                center_y = target.rois[0].rect.y_offset + target.rois[0].rect.height / 2
                road_list.append([center_x, center_y])
                if center_y > closest_C_road[1]:
                    closest_C_road[0], closest_C_road[1] = center_x, center_y

            elif target.rois[0].type == 'P':
                P_center_x = target.rois[0].rect.x_offset + target.rois[0].rect.width / 2
                P_center_y = target.rois[0].rect.y_offset + target.rois[0].rect.height / 2


        # 发布执行量
        if self.car_state.check_state("follow"):
            if P_center_y > 320:
                self.twist.linear.x = 0.0
                self.twist.angular.z = 0.0
                self.cmd_vel_pub.publish(self.twist)
            else:
                if P_center_y > 0:
                    road_list = [(P_center_x, P_center_y)]
                # 计算巡线执行量
                for center in road_list:
                    error_x = self.car_state.compute_error(self.half_width - center[0])
                    # 权重函数 
                    # one_weight = self.compute_weight(246 - center[1])
                    one_weight = self.car_state.compute_weight(self.half_hight - center[1])
                    sum_error += error_x * one_weight
                    sum_weight += one_weight
                if sum_weight > 0:
                    self.twist.linear.x = 3.5 # 巡线默认速度
                    error = float(sum_error / sum_weight)
                    angle = error * 0.5 * self.twist.linear.x
                    self.twist.angular.z = angle
                    self.cmd_vel_pub.publish(self.twist)
                else:
                    self.twist.linear.x = 0.0
                    self.twist.angular.z = 0.0
                    self.cmd_vel_pub.publish(self.twist)
        elif self.car_state.check_state("stop"):
            self.twist.linear.x = 0.0
            self.twist.angular.z = 0.0
            self.cmd_vel_pub.publish(self.twist)


def main(args=None):
    rclpy.init(args=args)
    follower = Follower('line_follower')
    rclpy.spin(follower)
    follower.destroy_node()
    rclpy.shutdown()
