#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, Twist
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
from tf2_ros import Buffer, TransformListener, LookupException, ConnectivityException, ExtrapolationException
import tf_transformations
import math
import networkx as nx
import time
import numpy as np

class PrecisionWaypointSystem(Node):
    def __init__(self):
        super().__init__('precision_waypoint_system')
        self.navigator = BasicNavigator()
        
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        
        # TF Buffer 및 Listener 설정
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # 1. 맵 웨이포인트 (실제 좌표 확인 필수)
        self.waypoints = {
            'WP1': (0.435, -0.36), 'WP2': (0.435, 0.01), 'WP3': (0.435, 0.38),
            'WP4': (0.88, -0.36), 'WP5': (0.88, 0.01), 'WP6': (0.88, 0.38),
            'WP7': (1.325, -0.36), 'WP8': (1.325, 0.01), 'WP9': (1.325, 0.38)
        }
        
        # 2. 그래프 연결
        self.graph = nx.Graph()
        self.graph.add_edge('WP1', 'WP2'); self.graph.add_edge('WP2', 'WP3')
        self.graph.add_edge('WP4', 'WP5'); self.graph.add_edge('WP5', 'WP6')
        self.graph.add_edge('WP7', 'WP8'); self.graph.add_edge('WP8', 'WP9')
        self.graph.add_edge('WP1', 'WP4'); self.graph.add_edge('WP4', 'WP7')
        self.graph.add_edge('WP2', 'WP5'); self.graph.add_edge('WP5', 'WP8')
        self.graph.add_edge('WP3', 'WP6'); self.graph.add_edge('WP6', 'WP9')

    # ------------------------------------------------------------------
    # [NEW] TF 연결 대기 함수 (오류 해결의 핵심)
    # ------------------------------------------------------------------
    def wait_for_tf(self):
        """map -> base_footprint 변환이 가능해질 때까지 무한 대기"""
        self.get_logger().info("⏳ TF(map->base_footprint) 연결 대기 중...")
        while rclpy.ok():
            try:
                # 최신(Time 0) 변환 확인
                self.tf_buffer.lookup_transform('map', 'base_footprint', rclpy.time.Time())
                self.get_logger().info("✅ TF 연결 완료! 위치 추정 활성화됨.")
                return
            except (LookupException, ConnectivityException, ExtrapolationException):
                self.get_logger().warn("...TF 연결 대기 중 (AMCL/Nav2 상태 확인 필요)", throttle_duration_sec=2.0)
                time.sleep(1.0)
                # 스핀을 돌려줘야 TF 데이터가 갱신됨
                rclpy.spin_once(self, timeout_sec=0.1)

    def get_current_yaw(self):
        """안전하게 현재 Yaw 가져오기"""
        try:
            trans = self.tf_buffer.lookup_transform('map', 'base_footprint', rclpy.time.Time())
            q = trans.transform.rotation
            _, _, yaw = tf_transformations.euler_from_quaternion([q.x, q.y, q.z, q.w])
            return yaw
        except Exception:
            # 여기서 에러가 나면 None을 반환하여 루프에서 재시도하게 함
            return None

    def rotate_precision(self, target_yaw_rad):
        self.get_logger().info(f"🔄 [정밀 회전] 목표: {math.degrees(target_yaw_rad):.1f}도 정렬 시작")
        self.navigator.clearAllCostmaps() 

        cmd = Twist()

        while rclpy.ok():
            current_yaw = self.get_current_yaw()
            
            # TF 데이터를 못 받아왔으면 잠시 대기 후 재시도
            if current_yaw is None:
                self.get_logger().warn("TF 조회 실패, 재시도 중...")
                time.sleep(0.1)
                rclpy.spin_once(self, timeout_sec=0.1)
                continue

            error = target_yaw_rad - current_yaw
            # 각도 정규화 (-pi ~ pi)
            error = math.atan2(math.sin(error), math.cos(error))

            if abs(error) < 0.017: # 1도 이내
                self.cmd_pub.publish(Twist()) 
                self.get_logger().info("✅ 정렬 완료!")
                break

            kp = 2.0
            angular_vel = kp * error

            max_vel, min_vel = 0.85, 0.2
            if abs(angular_vel) > max_vel: angular_vel = max_vel * np.sign(angular_vel)
            elif abs(angular_vel) < min_vel: angular_vel = min_vel * np.sign(angular_vel)

            cmd.angular.z = angular_vel
            self.cmd_pub.publish(cmd)
            rclpy.spin_once(self, timeout_sec=0.01)

        time.sleep(0.5)

    # (이하 기존 경로 알고리즘은 그대로 유지 - 생략 없이 복사해 주세요)
    def get_candidate_wps(self, pos, tolerance=0.05):
        distances = []
        for name, coords in self.waypoints.items():
            dist = math.sqrt((pos[0]-coords[0])**2 + (pos[1]-coords[1])**2)
            distances.append((dist, name))
        min_dist = min(distances, key=lambda x: x[0])[0]
        return [name for dist, name in distances if dist <= (min_dist + tolerance)]

    def count_turns(self, path, start_pos, end_pos):
        raw_path = [start_pos] + [self.waypoints[wp] for wp in path] + [end_pos]
        clean_path = []
        if raw_path:
            clean_path.append(raw_path[0])
            for i in range(1, len(raw_path)):
                dist = math.sqrt((raw_path[i][0] - clean_path[-1][0])**2 + (raw_path[i][1] - clean_path[-1][1])**2)
                if dist > 0.01: clean_path.append(raw_path[i])
        
        if len(clean_path) < 3: return 0
        turns = 0
        for i in range(len(clean_path) - 2):
            ang1 = math.atan2(clean_path[i+1][1] - clean_path[i][1], clean_path[i+1][0] - clean_path[i][0])
            ang2 = math.atan2(clean_path[i+2][1] - clean_path[i+1][1], clean_path[i+2][0] - clean_path[i+1][0])
            if abs((ang2 - ang1 + math.pi) % (2 * math.pi) - math.pi) > 0.17: turns += 1
        return turns

    def get_first_straight_distance(self, path, start_pos, end_pos):
        raw_path = [start_pos] + [self.waypoints[wp] for wp in path] + [end_pos]
        clean_path = []
        if raw_path:
            clean_path.append(raw_path[0])
            for i in range(1, len(raw_path)):
                if math.sqrt((raw_path[i][0]-clean_path[-1][0])**2 + (raw_path[i][1]-clean_path[-1][1])**2) > 0.01:
                    clean_path.append(raw_path[i])
        if len(clean_path) < 2: return 0.0
        
        first_dist = math.sqrt((clean_path[1][0]-clean_path[0][0])**2 + (clean_path[1][1]-clean_path[0][1])**2)
        base_angle = math.atan2(clean_path[1][1]-clean_path[0][1], clean_path[1][0]-clean_path[0][0])
        
        for i in range(1, len(clean_path) - 1):
            dx, dy = clean_path[i+1][0]-clean_path[i][0], clean_path[i+1][1]-clean_path[i][1]
            if abs((math.atan2(dy, dx) - base_angle + math.pi) % (2 * math.pi) - math.pi) < 0.17:
                first_dist += math.sqrt(dx**2 + dy**2)
            else: break
        return first_dist

    def get_axis_preference(self, path, start_pos, end_pos):
        raw_path = [start_pos] + [self.waypoints[wp] for wp in path] + [end_pos]
        if len(raw_path) < 2: return 0
        dx = abs(raw_path[1][0] - raw_path[0][0])
        dy = abs(raw_path[1][1] - raw_path[0][1])
        return 0 if dx >= dy else 1

    def get_smart_route(self, start_pos, end_pos):
        start_cands = self.get_candidate_wps(start_pos)
        end_cands = self.get_candidate_wps(end_pos)
        routes = []
        for s in start_cands:
            for e in end_cands:
                if s == e: routes.append([s]); continue
                try: routes.extend(list(nx.all_shortest_paths(self.graph, s, e)))
                except: continue
        if not routes: return []
        
        return min(routes, key=lambda p: (
            len(p),
            self.count_turns(p, start_pos, end_pos),
            -self.get_first_straight_distance(p, start_pos, end_pos),
            self.get_axis_preference(p, start_pos, end_pos)
        ))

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
        print(f"\n--- [{description}] ---")
        route_wps = self.get_smart_route(start_pos, target_pos)
        
        filtered_wps = []
        for wp in route_wps:
            c = self.waypoints[wp]
            if math.sqrt((c[0]-start_pos[0])**2 + (c[1]-start_pos[1])**2) > 0.1 and \
               math.sqrt((c[0]-target_pos[0])**2 + (c[1]-target_pos[1])**2) > 0.1:
                filtered_wps.append(wp)
                
        coords_list = [self.waypoints[wp] for wp in filtered_wps]
        coords_list.append(target_pos)
        wp_names = filtered_wps + ["최종목적지"]

        current_pose = start_pos
        for i in range(len(coords_list)):
            next_target = coords_list[i]
            target_name = wp_names[i]
            
            dx, dy = next_target[0] - current_pose[0], next_target[1] - current_pose[1]
            dist = math.sqrt(dx**2 + dy**2)
            
            if i == len(coords_list) - 1 and dist < 0.05: required_yaw = math.radians(target_yaw_deg)
            else: required_yaw = math.atan2(dy, dx)

            self.rotate_precision(required_yaw)
            
            if i == len(coords_list) - 1: final_yaw = math.radians(target_yaw_deg)
            else: final_yaw = required_yaw
            
            pose = self.create_pose(next_target[0], next_target[1], final_yaw)
            print(f"🚀 [Nav2] {target_name}로 직진 시작")
            self.navigator.goToPose(pose)
            while not self.navigator.isTaskComplete(): pass 
            
            if self.navigator.getResult() == TaskResult.SUCCEEDED:
                print(f"✅ {target_name} 도착 완료")
                current_pose = next_target
            else:
                print("❌ 이동 실패")
                return target_pos
        return target_pos

    def run_full_mission(self, pickup_x, pickup_y, pickup_yaw):
        self.navigator.waitUntilNav2Active()
        
        # 1. 초기 위치 설정 (Nav2에게 알림)
        start_x, start_y = 0.265, -0.36
        init_pose = self.create_pose(start_x, start_y, 0.0)
        self.navigator.setInitialPose(init_pose)
        
        # 2. [중요] TF가 들어올 때까지 대기! (여기서 오류 해결)
        self.wait_for_tf()
        
        # 3. 미션 시작
        curr = (start_x, start_y)
        
        # 1단계
        curr = self.navigate_segment(curr, (pickup_x, pickup_y), pickup_yaw, "1단계: 픽업 이동")
        print(">>> 🤖 작업 중...")
        time.sleep(2.0)
        
        # 2단계
        drop_pos = self.waypoints['WP3']
        self.navigate_segment(curr, drop_pos, 180.0, "2단계: 하차 이동")
        print("🎉 미션 완료!")

def main():
    rclpy.init()
    node = PrecisionWaypointSystem()
    node.run_full_mission(1.325, 0.01, 90.0) # WP4': (0.88, -0.36), 'WP6': (0.88, 0.38), 'WP8': (1.325, 0.01), 'WP9': (1.325, 0.38)
    rclpy.shutdown()

if __name__ == '__main__':
    main()