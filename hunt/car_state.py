import rclpy
import numpy as np
from nav_msgs.msg import Odometry

# 抽象状态基类
class CarState():
    def __init__(self):
        self.state_dic = {"follow" : 0, "warning" : 1, "danger" : 2, "recover" : 3, "stop": 4}
    #   self.state_list = ["follow", "warning", "danger", "recover"]
        self.now_state = 0
        self.avoid_dir = 0
        self.safe_dis_compensation = 0
        self.avoid_factor = 1.0
        self.half_width = 320
    
    def set_state(self, state_name):
       self.now_state = self.state_dic[state_name]

    def check_state(self, state_name):
       return self.now_state == self.state_dic[state_name]

    # 1 左避障 -1 右避障 0 不避障
    def get_avoid_dir(self, car_vs_road_dir, obstacle_vs_road_dir, obstacle_vs_car_dir):
        # 障碍物在车的右边
        if obstacle_vs_car_dir == -1:
            return 1 # 左避障
        # 障碍物在车的左边
        elif obstacle_vs_car_dir == 1:
            return -1 # 右避障
        # 障碍物在车的中部
        elif obstacle_vs_car_dir == 0:
            if car_vs_road_dir == 1:
                return 1 # 左避障
            elif car_vs_road_dir == -1:
                return -1 # 右避障
            elif car_vs_road_dir == 0:
                if obstacle_vs_road_dir == 1:
                    return -1 # 右避障
                elif obstacle_vs_road_dir == -1:
                    return 1 # 左避障
                else:
                    return 0 # 不避障
            else:
                return 0 # 不避障
        # 无法判断障碍物和车的位置
        else:
            return 0 # 不避障
            
        # 高度反映距离 距离正比视野内的安全区域
    def judge_danger(self, closest_obstacle, compensation):
        obstacle_x, obstacle_y, height, width = closest_obstacle
        for i in range(0, width):
            x = obstacle_x + i
            if x >= 320:
                if 1.05 * (x  - self.half_width - compensation) + 250 < obstacle_y + height:
                    return True
            else:
                if -1.2 * (x  - self.half_width + compensation) + 200 < obstacle_y + height:
                    return True
        return False

    def bottom2safe_dis(self, bottom_y, compensation):
        if bottom_y > 250:
            safe_dis = (bottom_y - 250) / 1.05 + (bottom_y - 200) / 1.2 + 2 * compensation
            xl = self.half_width - (bottom_y - 200) / 1.2 + compensation
            xr = (bottom_y - 250) / 1.05 + self.half_width - compensation
            return (safe_dis, xl, xr)
        else:
            return (0, 320, 320)
    def avoid_aim_pix(self, move_dir, closest_obstacle, compensation):
        obstacle_x, obstacle_y, height, width = closest_obstacle
        if move_dir == 1: # 左避障
            _, _, xr = self.bottom2safe_dis(obstacle_y + height, compensation)
            # print(safe_dis, xl, xr)
            if xr > obstacle_x:
                return xr - obstacle_x
            else:
                return 0
        elif move_dir == -1:
            _, xl, _ = self.bottom2safe_dis(obstacle_y + height, compensation)
            # print(safe_dis, xl, xr)
            if xl < obstacle_x + width:
                return obstacle_x + width - xl
            else:
                return 0
    def horizon_pix2meters(self, y, pix):
        x = y
        # return (-0.0000227*x+0.00835)*pix
        return (-0.0000167*x+0.00835)*pix
    
    def vertical_pix2meters(self, y):
        x = y
        return -0.01*x+3.6

    def horizon_meters2angle(self, x):
        # print("delta", x)
        return x*10.0

    def euler_from_quaternion(self, quat):
        """从四元数计算偏航角 (绕Z轴的旋转角度)"""
        # 简化的四元数转欧拉角计算（只需要偏航角）
        yaw = np.arctan2(
            2.0 * (quat.w * quat.z + quat.x * quat.y),
            1.0 - 2.0 * (quat.y * quat.y + quat.z * quat.z)
        )
        return yaw
        
    def compute_safe_dis(self, height):
        return 0.3*height + 30.0
        # return 1.6*height-170  # half_dis
        # if height
        # return -0.0016233766233766209*height*height+1.4090909090909083*height-24.675324675324624
        # return -0.00020833333333333337*height*height+0.2958333333333333*height+50
    def compute_error(self, x):
        return 2.331e-12*x*x*x*x*x+1.654e-24*x*x*x*x-7.4599e-8*x*x*x+0.01288*x
    def compute_weight(self, x):
        return 100 * (1.03 ** x)
    def compute_offset(self, x, dis):
        # return 0.000013020833333333255*x*x+0.036458333333333336*x
        a = -0.00003928571428571428*x*x+0.018142857142857145*x
        b = 1
        # if dis < 400:
        #     b = (400 - dis) / 2
        # else:
        #     b = 1
        return a*b

    def start2des_dis_angle(self, init_yaw, init_pos, now_pos):
        # 计算位移差
        dx = now_pos.x - init_pos.x
        dy = now_pos.y - init_pos.y
        
        # 转换到初始坐标系 (初始朝向为X正轴)
        local_x = dx * np.cos(init_yaw) + dy * np.sin(init_yaw)
        local_y = -dx * np.sin(init_yaw) + dy * np.cos(init_yaw)
        
        # 计算极坐标参数
        distance = np.hypot(local_x, local_y)  # 欧氏距离
        
        # 计算角度 (-180°~180° 范围)
        angle_rad = np.arctan2(local_y, local_x)
        # angle_deg = np.degrees(angle_rad)
        
        return angle_rad, distance

    def start2des_x_y(self, init_yaw, init_pos, now_pos):
        # 计算位移差
        dx = now_pos.x - init_pos.x
        dy = now_pos.y - init_pos.y
        
        # 转换到初始坐标系 (初始朝向为X正轴)
        local_x = dx * np.cos(init_yaw) + dy * np.sin(init_yaw)
        local_y = -dx * np.sin(init_yaw) + dy * np.cos(init_yaw)
        
        return local_x, local_y

    def compute_proportion(self, distance):
        # x = distance
        # return +0.017850056689342395*x*x*x-0.3033786848072562*x*x+1.4669203514739229*x-0.1813917233560091
        # if distance < 0.8:
        #     vel = 0.5
        # elif distance < 2.5:
        #     vel = 1.0
        # else:
        #     vel = 1.2
        # return vel
        return 1.6*distance
    
    def compute_integration(self, o_integration, distance):
        # if distance < 0.8:
        #     n_integration = 0.002
        # elif distance < 2.5:
        #     n_integration = 0.005
        # else:
        #     n_integration = 0.010
        
        # if distance < 1.5:
        #     if o_integration + n_integration > 0.5:
        #         return 0.5
        #     else:
        #         return o_integration + n_integration
        # else:
        #     if o_integration + n_integration > 1.0:
        #         return 1.0
        #     else:
        #         return o_integration + n_integration
        n_integration = distance * 0.350
        integration = o_integration + n_integration
        p_vel = self.compute_proportion(distance) * 0.9
        if integration > p_vel:
            return p_vel
        else:
            return integration
    
    def compute_differetial(self, n_dis_yaw, l_dis_yaw):
        n_dis, l_dis = n_dis_yaw[0], l_dis_yaw[0]
        if (n_dis_yaw[1] >= 0 and l_dis_yaw[1] >= 0) or (n_dis_yaw[1] <= 0 and l_dis_yaw[1] <= 0):
            d_dis = n_dis - l_dis
        else:
            d_dis = n_dis + l_dis
        # print(d_dis)
        # if d_dis < 0.1:
        #     differetial = 3*d_dis
        # elif d_dis < 0.5:
        #     differetial = 1*d_dis
        # else:
        #     differetial = 0.1*d_dis
        # if d_dis 
        return d_dis * 18
    def pos_trans_back(self, init_yaw, init_pos, now_pos):
        odom = Odometry()
        x1 = now_pos.x * np.cos(init_yaw) - now_pos.y * np.sin(init_yaw)
        y1 = now_pos.x * np.sin(init_yaw) + now_pos.y * np.cos(init_yaw)
        odom.pose.pose.position.x, odom.pose.pose.position.y, odom.pose.pose.position.z = init_pos.x + x1 ,init_pos.y + y1, 0.0
        return odom.pose.pose.position
        
