#!/usr/bin/env python3
import math
import time
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, Twist
from sensor_msgs.msg import LaserScan
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
import tf_transformations
import numpy as np

class LovoAutoHybridNavigator(Node):
    def __init__(self):
        super().__init__('lovo_auto_hybrid_navigator')
        
        # 1. 통신 설정
        self.scan_sub = self.create_subscription(LaserScan, '/scan', self.scan_callback, 10)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.latest_scan = None
        self.navigator = BasicNavigator()
        
        # 상태 변수
        self.is_in_corridor = False
        self.corridor_threshold = 0.20  # 20cm 이내에 양쪽 벽이 있으면 통로로 간주

    def scan_callback(self, msg):
        self.latest_scan = msg

    def get_quaternion(self, yaw_deg):
        q = tf_transformations.quaternion_from_euler(0, 0, math.radians(yaw_deg))
        return q

    def create_pose(self, x, y, yaw):
        pose = PoseStamped()
        pose.header.frame_id = 'map'
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x = float(x)
        pose.pose.position.y = float(y)
        q = self.get_quaternion(yaw)
        pose.pose.orientation.x, pose.pose.orientation.y, pose.pose.orientation.z, pose.pose.orientation.w = q
        return pose

    def check_corridor(self):
        """실시간으로 양옆에 벽이 있는지 확인"""
        if not self.latest_scan:
            return False
            
        num = len(self.latest_scan.ranges)
        left = self.latest_scan.ranges[int(num * 0.25)]
        right = self.latest_scan.ranges[int(num * 0.75)]
        
        # 양쪽 거리가 모두 임계값(20cm)보다 작으면 통로 진입으로 판단
        if left < self.corridor_threshold and right < self.corridor_threshold:
            return True
        return False

    def drive_corridor_pd(self, speed=0.07):
        self.get_logger().info("==> [모드 전환] LiDAR 정밀 제어 시작")
        self.navigator.clearAllCostmaps()

        twist = Twist()
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.01)
            if not self.latest_scan: continue

            num = len(self.latest_scan.ranges)
            left = self.latest_scan.ranges[int(num * 0.25)]
            right = self.latest_scan.ranges[int(num * 0.75)]

            # 1. 탈출 조건 확인 (양옆 벽이 사라짐)
            if left > 0.25 or right > 0.25:
                self.get_logger().info("==> 통로 끝 감지! 여유 주행을 시작합니다.")

                # [핵심] 여유 주행 로직: 0.8초 동안 직선으로만 전진 (회전 x)
                # 로봇 몸체(12cm)가 완전히 빠져나가도록 유도
                extra_drive_start = time.time()
                while (time.time() - extra_drive_start) < 1.75:
                    twist.linear.x = speed
                    twist.angular.z = 0.0 # 회전은 절대 하지 않음
                    self.cmd_pub.publish(twist)
                    time.sleep(0.05)

                break # 전체 루프 탈출

            # 2. 통로 내부 주행 (PD 제어)
            l_val = left if not (np.isinf(left) or np.isnan(left)) else 0.25
            r_val = right if not (np.isinf(right) or np.isnan(right)) else 0.25

            twist.linear.x = speed
            twist.angular.z = 1.8 * (l_val - r_val)
            self.cmd_pub.publish(twist)
    
        # 3. 정지 및 Nav2 복귀 준비
        self.cmd_pub.publish(Twist()) # 정지
        self.navigator.clearAllCostmaps() # [중요] 유령 장애물 제거
        time.sleep(1.0) # 센서 데이터 갱신 대기
        self.get_logger().info("==> 여유 주행 완료. Nav2 제어권 복귀.")

    def navigate_to_goal_auto_hybrid(self, goal_pose):
        """목적지까지 가되, 통로를 만나면 자동으로 PD제어로 전환"""
        self.navigator.goToPose(goal_pose)
        
        while not self.navigator.isTaskComplete():
            rclpy.spin_once(self, timeout_sec=0.1)
            
            # 주행 중 실시간으로 통로 여부 감시
            if self.check_corridor():
                self.drive_corridor_pd()
                # 통로를 빠져나온 후, 다시 원래 목적지로 Nav2 명령 재전송
                print("==> 목적지 재설정 및 주행 재개")
                self.navigator.goToPose(goal_pose)

        result = self.navigator.getResult()
        return result

def main():
    rclpy.init()
    hybrid_nav = LovoAutoHybridNavigator()
    
    print("Nav2 활성화 대기 중...")
    hybrid_nav.navigator.waitUntilNav2Active()

    # 1. 초기 위치 설정 및 안정화 [cite: 22, 23]
    initial_pose = hybrid_nav.create_pose(0.25, -0.36, 0)
    hybrid_nav.navigator.setInitialPose(initial_pose)
    time.sleep(4.0) 
    hybrid_nav.navigator.clearAllCostmaps()

    # 2. 미션 수행
    target_goal = hybrid_nav.create_pose(0.87, 0.36, 180)
    print(f"\n목적지 이동 시작: {target_goal.pose.position.x}, {target_goal.pose.position.y}")
    
    result = hybrid_nav.navigate_to_goal_auto_hybrid(target_goal)
    
    if result == TaskResult.SUCCEEDED:
        print("\n임무 성공!")
    else:
        print("\n임무 실패.")

    rclpy.shutdown()

if __name__ == '__main__':
    main()
