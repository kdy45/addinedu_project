#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
import tf_transformations
import math
import networkx as nx
import time

class WaypointDeliverySystem(Node):
    def __init__(self):
        super().__init__('waypoint_delivery_system')
        self.navigator = BasicNavigator()
        
        # 1. 맵의 주요 웨이포인트 좌표 (실제 맵에 맞춰 수정 필수!)
        # 예시: 3x3 격자
        self.waypoints = {
            'WP1': (0.435, -0.36), 'WP2': (0.435, 0.01), 'WP3': (0.435, 0.38), # WP3가 하차 지점
            'WP4': (0.88, -0.36), 'WP5': (0.88, 0.01), 'WP6': (0.88, 0.38),
            'WP7': (1.325, -0.36), 'WP8': (1.325, 0.01), 'WP9': (1.325, 0.38)
        }
        
        # 2. 이동 가능한 경로 그래프 연결
        self.graph = nx.Graph()
        self.graph.add_edge('WP1', 'WP2'); self.graph.add_edge('WP2', 'WP3')
        self.graph.add_edge('WP4', 'WP5'); self.graph.add_edge('WP5', 'WP6')
        self.graph.add_edge('WP7', 'WP8'); self.graph.add_edge('WP8', 'WP9')
        self.graph.add_edge('WP1', 'WP4'); self.graph.add_edge('WP4', 'WP7')
        self.graph.add_edge('WP2', 'WP5'); self.graph.add_edge('WP5', 'WP8')
        self.graph.add_edge('WP3', 'WP6'); self.graph.add_edge('WP6', 'WP9')

    def find_nearest_wp(self, pos):
        """가장 가까운 웨이포인트 찾기"""
        min_dist = float('inf')
        nearest_wp = None
        for name, coords in self.waypoints.items():
            dist = math.sqrt((pos[0]-coords[0])**2 + (pos[1]-coords[1])**2)
            if dist < min_dist:
                min_dist = dist
                nearest_wp = name
        return nearest_wp

    def count_turns(self, path):
        """회전 횟수가 적은 경로를 찾기 위한 헬퍼 함수"""
        if len(path) < 3: return 0
        turns = 0
        for i in range(len(path) - 2):
            p1, p2, p3 = self.waypoints[path[i]], self.waypoints[path[i+1]], self.waypoints[path[i+2]]
            vec1 = (p2[0]-p1[0], p2[1]-p1[1])
            vec2 = (p3[0]-p2[0], p3[1]-p2[1])
            if (abs(vec1[0]) > 0) != (abs(vec2[0]) > 0): # 방향 전환 감지
                turns += 1
        return turns

    def get_smart_route(self, start_pos, end_pos):
        """최단 거리 + 최소 회전 경로 생성"""
        start_wp = self.find_nearest_wp(start_pos)
        end_wp = self.find_nearest_wp(end_pos)
        
        if start_wp == end_wp: return []

        try:
            # 모든 최단 경로 후보 검색
            all_paths = list(nx.all_shortest_paths(self.graph, start_wp, end_wp))
            # 그 중 회전이 가장 적은 경로 선택
            best_path = min(all_paths, key=lambda p: self.count_turns(p))
            return best_path
        except nx.NetworkXNoPath:
            return []

    def create_pose(self, x, y, yaw_rad):
        pose = PoseStamped()
        pose.header.frame_id = 'map'
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x = float(x)
        pose.pose.position.y = float(y)
        q = tf_transformations.quaternion_from_euler(0, 0, yaw_rad)
        pose.pose.orientation.x, pose.pose.orientation.y, pose.pose.orientation.z, pose.pose.orientation.w = q
        return pose

    def navigate_segment(self, start_pos, target_pos, target_yaw_deg, description="이동"):
        print(f"\n--- [{description}] 경로 계산 중 ---")
        
        # 1. 경로 계획 (스마트 라우팅)
        route_wps = self.get_smart_route(start_pos, target_pos)
        
        # 좌표 리스트 변환
        coords_list = [self.waypoints[wp] for wp in route_wps]
        coords_list.append(target_pos) 
        
        # 웨이포인트 이름 리스트 (로그 출력용)
        # 예: ['WP1', 'WP2', '최종목적지']
        wp_names = route_wps + ["최종목적지"]

        # 2. Pose 생성 (각도 자동 계산 유지)
        # followWaypoints는 각 지점에서 멈추므로, 다음 지점을 바라보게 도착하는 것이 유리함
        poses = []
        for i in range(len(coords_list)):
            cx, cy = coords_list[i]
            if i == len(coords_list) - 1:
                yaw = math.radians(target_yaw_deg)
            else:
                nx_x, nx_y = coords_list[i+1]
                yaw = math.atan2(nx_y - cy, nx_x - cx)
            poses.append(self.create_pose(cx, cy, yaw))

        # 3. [변경] followWaypoints 실행
        print(f"🚀 총 {len(poses)}개의 웨이포인트를 순차 주행합니다.")
        self.navigator.followWaypoints(poses)

        # ---------------------------------------------------------
        # [핵심] Nav2가 주는 '인덱스' 피드백 활용
        # ---------------------------------------------------------
        current_index = 0
        last_reported_index = -1 # 중복 출력 방지용
        
        while not self.navigator.isTaskComplete():
            feedback = self.navigator.getFeedback()
            
            if feedback:
                # Nav2가 알려주는 '현재 목표 인덱스'
                current_index = feedback.current_waypoint
                
                # 인덱스가 바뀌었으면 (이전 웨이포인트 도착 완료)
                if current_index > last_reported_index:
                    # 방금 도착한 곳은 current_index - 1 번째임
                    if current_index > 0:
                        arrived_wp_name = wp_names[current_index - 1]
                        print(f"✅ [도착] {arrived_wp_name} 통과 완료! -> 다음: {wp_names[current_index]}")
                    
                    last_reported_index = current_index
            
            # 피드백 주기 조절 (0.1초)
            # time.sleep(0.1)
        
        # ---------------------------------------------------------

        result = self.navigator.getResult()
        if result == TaskResult.SUCCEEDED:
            print(f"🏁 [{description}] 최종 도착 완료!")
        else:
            print(f"❌ [{description}] 이동 실패 또는 취소됨!")
            
        return target_pos

    def run_full_mission(self, pickup_x, pickup_y, pickup_yaw):
        self.navigator.waitUntilNav2Active()
        
        # ==========================================
        # [수정] 0단계: 초기 위치(Initial Pose) 설정
        # ==========================================
        # 로봇이 실제로 출발하는 위치와 방향을 정확히 입력해야 합니다.
        start_x = 0.265
        start_y = -0.36
        start_yaw_deg = 0.0  # 시작할 때 로봇이 보고 있는 각도 (도 단위)
        
        # 1. Pose 생성 및 Nav2에 설정
        initial_pose = self.create_pose(start_x, start_y, math.radians(start_yaw_deg))
        self.navigator.setInitialPose(initial_pose)
        
        print(f"📍 초기 위치 설정 완료: ({start_x}, {start_y})")
        
        # 2. [중요] 위치 안정화 대기 (AMCL 파티클이 모일 시간 주기)
        print("⌛ 위치 안정화 및 맵 갱신 대기 (3.5초)...")
        time.sleep(3.5) 
        
        # 3. 경로 계산을 위한 현재 위치 변수 초기화
        current_pos = (start_x, start_y)
        
        # ==========================================
        # 1단계: 작업 위치(Goal Pos)로 이동하여 물건 수령
        # ==========================================
        pickup_pos = (pickup_x, pickup_y)
        # 로봇팔 작업 위치로 이동 (pickup_yaw 방향을 보며 도착)
        current_pos = self.navigate_segment(current_pos, pickup_pos, pickup_yaw, "1단계: 물건 수령지로 이동")
        
        print(">>> 🤖 로봇팔 작업 대기 중 (3초)...")
        time.sleep(3.0) 
        print(">>> 📦 물건 적재 완료! 하차지로 출발합니다.")

        # ==========================================
        # 2단계: 최종 하차 지점(WP3)으로 이동
        # ==========================================
        dropoff_wp_name = 'WP3'
        dropoff_pos = self.waypoints[dropoff_wp_name]
        
        # 하차 시 로봇이 바라볼 각도 (필요에 따라 수정)
        dropoff_yaw = 180.0 
        
        self.navigate_segment(current_pos, dropoff_pos, dropoff_yaw, f"2단계: 하차지({dropoff_wp_name})로 이동")
        
        print("\n🎉 모든 배송 미션 완료!")

def main():
    rclpy.init()
    bot = WaypointDeliverySystem()
    
    # 로봇팔 작업 위치 (Goal Point) 입력
    # 예: (1.325, 0.01) 위치에서 90도를 보고 멈춤
    bot.run_full_mission(1.325, 0.01, 90.0) # WP8
    
    rclpy.shutdown()

if __name__ == '__main__':
    main()