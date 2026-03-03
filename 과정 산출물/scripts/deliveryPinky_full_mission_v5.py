#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, Twist
from std_msgs.msg import String
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
from tf2_ros import Buffer, TransformListener, LookupException, ConnectivityException, ExtrapolationException
import tf_transformations
import math
import networkx as nx
import time
import numpy as np
import sys
from pinkylib import IR


class PinkyStateMachine(Node):
    def __init__(self, robot_id):
        super().__init__(f'pinky_machine_{robot_id}')
        self.robot_id = robot_id
        
        self.state = 6       
        self.battery = 80.0  
        self.current_job = None 
        self.current_slot_num = 0 
        
        self.navigator = BasicNavigator()
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.traffic_pub = self.create_publisher(String, '/traffic/request', 10)
        self.traffic_sub = self.create_subscription(String, '/traffic/response', self.traffic_callback, 10)
        
        self.server_cmd = None # 단일 통신 채널 변수

        self.create_timer(3.0, self.battery_callback)

        try:
            self.ir_sensor = IR()
            self.get_logger().info("IR Sensor Initialized.")
        except Exception:
            self.ir_sensor = None
            
        self.VAL_MIN, self.VAL_MAX, self.STOP_LINE_VAL = 215, 4095, 3600
        self.BASE_SPEED_MPS = 0.08 
        self.KP = 0.003

        self.waypoints = {
            'WP1': (0.435, -0.36), 'WP2': (0.435, 0.01), 'WP3': (0.435, 0.38),
            'WP4': (0.88, -0.36), 'WP5': (0.88, 0.01), 'WP6': (0.88, 0.38),
            'WP7': (1.325, -0.36), 'WP8': (1.325, 0.01), 'WP9': (1.325, 0.38),
            'WP10': (0.205, -0.36), 'WP11': (-0.015, -0.36), 'WP12': (-0.235, -0.36)
        }
        self.graph = nx.Graph()
        self.graph.add_edge('WP1', 'WP2'); self.graph.add_edge('WP2', 'WP3')
        self.graph.add_edge('WP4', 'WP5'); self.graph.add_edge('WP5', 'WP6')
        self.graph.add_edge('WP7', 'WP8'); self.graph.add_edge('WP8', 'WP9')
        self.graph.add_edge('WP1', 'WP4'); self.graph.add_edge('WP4', 'WP7')
        self.graph.add_edge('WP2', 'WP5'); self.graph.add_edge('WP5', 'WP8')
        self.graph.add_edge('WP3', 'WP6'); self.graph.add_edge('WP6', 'WP9')
        self.graph.add_edge('WP12', 'WP11'); self.graph.add_edge('WP11', 'WP10'); self.graph.add_edge('WP10', 'WP1')

    def battery_callback(self):
        if self.state == 6:
            self.battery += 5.0
            if self.battery > 100.0: self.battery = 100.0
        else:
            self.battery -= 2.0
            if self.battery < 0.0: self.battery = 0.0

    def traffic_callback(self, msg):
        try:
            parts = msg.data.split('|')
            if parts[0] == self.robot_id:
                self.server_cmd = parts # 나에게 온 메시지만 캡처
        except IndexError:
            pass

    # =========================================================
    # [핵심] 신뢰성 있는 통신 마스터 함수 (ACK 대기 및 재전송)
    # =========================================================
    def reliable_request(self, req_str, expected_ack_types, timeout_sec=1.5):
        """
        서버에 req_str을 보내고, expected_ack_types 중 하나가 올 때까지 대기.
        timeout_sec 이내에 응답이 없으면 다시 전송 (무한 반복)
        """
        if isinstance(expected_ack_types, str):
            expected_ack_types = [expected_ack_types]
            
        msg = String()
        msg.data = req_str
        
        while rclpy.ok():
            self.traffic_pub.publish(msg)
            # print(f"📡 [발신] {req_str}")
            
            steps = int(timeout_sec / 0.1)
            for _ in range(steps):
                rclpy.spin_once(self, timeout_sec=0.1)
                if self.server_cmd and self.server_cmd[1] in expected_ack_types:
                    res = self.server_cmd
                    self.server_cmd = None
                    return res
            # 타임아웃 발생 -> 바깥 while문 루프에 의해 다시 publish 됨

    def report_state(self, state_num):
        self.state = state_num
        self.reliable_request(f"REPORT_STATE|{self.robot_id}|{state_num}", "REPORT_ACK")
        print(f"✅ State {state_num} 전환 보고 완료")

    # =========================================================
    # Main State Machine
    # =========================================================
    def run_state_machine(self):
        self.navigator.waitUntilNav2Active()
        self.initialize_pose()
        
        self.report_state(6)
        if self.robot_id == "robot1":
            self.current_slot_num = 3 
        if self.robot_id == "robot2":
            self.current_slot_num = 2
        if self.robot_id == "robot3":
            self.current_slot_num = 1 
        
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)
            
            # --- State 1: 운송 대기 ---
            if self.state == 1:
                if self.battery < 80.0:
                    print("⚠️ 배터리 부족. 충전 모드 복귀.")
                    self.report_state(6)
                    continue
                
                if self.current_slot_num != 3:
                    print(f"🚫 3번 슬롯 대기 중... (현재: {self.current_slot_num}번)")
                    self.report_state(6) 
                    continue

                if self.current_job is None:
                    print(f"[{self.robot_id}] 작업 요청 중...")
                    # [V5] 응답이 올 때까지 끈질기게 요청
                    res = self.reliable_request(f"REQ_TASK|{self.robot_id}", "DISPATCH")
                    self.current_job = res[2]
                    print(f"✅ 작업 할당됨! 픽업지: {self.current_job}")
                    self.current_slot_num = 0 
                    self.report_state(2)
            
            # --- State 2: 운송중 ---
            elif self.state == 2:
                print(f"[{self.robot_id}] State 2: 운송 시작")
                cands = self.get_candidate_wps(self.get_current_xy())
                curr_node = cands[0] if cands else "Start_Point"
                
                pickup_pos = self.waypoints[self.current_job]
                arm_target_pos = self.waypoints['WP5'] 
                dx = arm_target_pos[0] - pickup_pos[0]
                dy = arm_target_pos[1] - pickup_pos[1]
                target_yaw_deg = math.degrees(math.atan2(dy, dx))
                
                self.navigate_segment(curr_node, self.current_job, target_yaw_deg, "픽업 이동")
                print(">>> 📦 적재 (3초)")
                time.sleep(3.0)
                
                self.navigate_segment(self.current_job, 'WP3', 180.0, "하차지 이동")
                self.report_state(3)
                
            # --- State 3: 출고중 ---
            elif self.state == 3:
                print(f"[{self.robot_id}] 패킹 구역 확인...")
                while rclpy.ok():
                    # [V5] 응답이 BUSY면 1초 쉬고 다시 물어봄
                    res = self.reliable_request(f"CHECK_PACKING|{self.robot_id}", ["PACKING_AREA_FREE", "PACKING_AREA_BUSY"])
                    if res[1] == "PACKING_AREA_FREE":
                        break
                    print("⏳ 사용 중... 대기")
                    time.sleep(1.0)
                
                print(f"[{self.robot_id}] 라인 주행 시작")
                self.follow_line_until_stop(stop_count_target=1)
                self.report_state(4)
                
            # --- State 4: 패킹 대기 ---
            elif self.state == 4:
                print(f"[{self.robot_id}] 패킹 진행 중...")
                # [V5] 서버가 PACKING_DONE을 보낼 때까지 무한 대기 (내부적으로 1.5초마다 재요청)
                self.reliable_request(f"PACKING_START|{self.robot_id}", "PACKING_DONE", timeout_sec=2.0)
                print("✅ 패킹 완료!")
                self.report_state(5)

            # --- State 5: 복귀 ---
            elif self.state == 5:
                print(f"[{self.robot_id}] 충전소 슬롯 요청...")
                res = self.reliable_request(f"CHARGING_REQ|{self.robot_id}", "CHARGING_ASSIGN")
                assigned_slot = int(res[2])
                print(f">>> {assigned_slot}번 충전소로 이동")
                
                self.current_slot_num = assigned_slot
                self.escape_stop_line()
                self.follow_line_until_stop(stop_count_target=assigned_slot)
                
                print(f"🏁 충전소 도착.")
                self.report_state(6)

            # --- State 6: 충전 (능동적 당겨짐) ---
            elif self.state == 6:
                if self.battery >= 80.0 and self.current_slot_num == 3:
                    print(f"🔋 출구 도착 및 충전 완료. State 1 전환.")
                    self.report_state(1)
                    time.sleep(1.0)
                    continue
                
                # [V5 핵심] 내가 3번 슬롯이 아니면 주기적으로 서버에 이동 가능한지 "질문"
                if self.current_slot_num < 3:
                    res = self.reliable_request(f"CHECK_ADVANCE|{self.robot_id}|{self.current_slot_num}", ["ADVANCE_OK", "STAY"], timeout_sec=1.5)
                    if res[1] == "ADVANCE_OK":
                        print(f"[{self.robot_id}] 📢 전진 승인 획득!")
                        self.escape_stop_line()
                        self.follow_line_until_stop(stop_count_target=1)
                        self.current_slot_num = int(res[2])
                        print(f"✅ 전진 완료. (현재: {self.current_slot_num}번)")
                    else:
                        time.sleep(1.0) # STAY 응답 시 1초 대기 후 다시 질문
                else:
                    time.sleep(1.0)

    # =========================================================
    # Navigation & Traffic
    # =========================================================
    def navigate_segment(self, start_node, target_node, yaw_deg, desc):
        start_pos = self.waypoints[start_node]
        target_pos = self.waypoints[target_node]
        route_wps = self.get_smart_route(start_pos, target_pos)
        
        filtered_wps = []
        for wp in route_wps:
            c = self.waypoints[wp]
            d_start = math.sqrt((c[0]-start_pos[0])**2 + (c[1]-start_pos[1])**2)
            d_target = math.sqrt((c[0]-target_pos[0])**2 + (c[1]-target_pos[1])**2)
            if d_start > 0.05 and d_target > 0.05: filtered_wps.append(wp)

        full_route = filtered_wps + [target_node]
        curr_node_name = start_node
        curr_pos = start_pos

        for next_wp_name in full_route:
            next_pos = self.waypoints[next_wp_name]
            
            # [V5] 통행 승인 획득
            self.request_access(curr_node_name, next_wp_name)
            
            dx, dy = next_pos[0] - curr_pos[0], next_pos[1] - curr_pos[1]
            dist = math.sqrt(dx**2 + dy**2)
            if next_wp_name == target_node and dist < 0.1: req_yaw = math.radians(yaw_deg)
            else: req_yaw = math.atan2(dy, dx)

            self.rotate_precision(req_yaw)
            
            pose = self.create_pose(next_pos[0], next_pos[1], req_yaw)
            self.navigator.goToPose(pose)
            
            while not self.navigator.isTaskComplete(): pass 

            if self.navigator.getResult() == TaskResult.SUCCEEDED:
                self.release_access(curr_node_name, next_wp_name)
                curr_node_name = next_wp_name
                curr_pos = next_pos
            else:
                print("❌ 이동 실패")
                return
            
    def request_access(self, curr, next_n):
        print(f"🚦 진입 요청: {curr}->{next_n}")
        while rclpy.ok():
            res = self.reliable_request(f"REQUEST|{self.robot_id}|{curr}|{next_n}", ["APPROVED", "WAIT"], timeout_sec=1.0)
            if res[1] == "APPROVED":
                print("🚀 승인됨!")
                return
            # WAIT 시 루프 돌며 재요청
            time.sleep(0.5)

    def release_access(self, prev, curr):
        self.reliable_request(f"RELEASE|{self.robot_id}|{prev}|{curr}", "RELEASE_ACK")

    # =========================================================
    # Line Tracing
    # =========================================================
    def escape_stop_line(self):
        print(">>> 🦶 정지선 탈출...")
        cmd = Twist()
        cmd.linear.x = 0.035
        while rclpy.ok():
            err = self.get_line_error()
            if err != "STOP":
                time.sleep(0.1) 
                self.cmd_pub.publish(Twist()) 
                break
            self.cmd_pub.publish(cmd)
            time.sleep(0.05)

    def follow_line_until_stop(self, stop_count_target=1):
        detected = 0
        cmd = Twist()
        rate = self.create_rate(30)
        on_stop_line = False
        white_line_count = 0 
        
        while rclpy.ok():
            err = self.get_line_error()
            if err == "STOP":
                white_line_count = 0 
                if not on_stop_line:
                    detected += 1
                    on_stop_line = True
                    if detected >= stop_count_target:
                        self.cmd_pub.publish(Twist())
                        break
            elif err in ["CORNER_LEFT", "CORNER_RIGHT"]:
                direction = "좌회전" if err == "CORNER_LEFT" else "우회전"
                turn_sign = 1.0 if err == "CORNER_LEFT" else -1.0
                cmd.linear.x, cmd.angular.z = 0.05, 0.0
                self.cmd_pub.publish(cmd); time.sleep(0.4) 
                cmd.linear.x, cmd.angular.z = 0.0, 0.6 * turn_sign
                self.cmd_pub.publish(cmd); time.sleep(0.5)
                while rclpy.ok():
                    curr_vals = self.ir_sensor.read_ir()
                    if curr_vals and curr_vals[1] > 2500: 
                        self.cmd_pub.publish(Twist()); break
                    cmd.angular.z = 0.4 * turn_sign
                    self.cmd_pub.publish(cmd); rate.sleep()
                white_line_count, on_stop_line = 0, False
            elif err == "LOST":
                self.cmd_pub.publish(Twist()) 
            else:
                white_line_count += 1
                if white_line_count > 5: on_stop_line = False 
                angular = max(min(err * self.KP, 1.0), -1.0)
                cmd.linear.x, cmd.angular.z = self.BASE_SPEED_MPS, angular
                self.cmd_pub.publish(cmd)
            rate.sleep()
        time.sleep(0.5)

    def get_line_error(self):
        if not self.ir_sensor: return 0.0
        vals = self.ir_sensor.read_ir()
        if not vals: return None
        l, c, r = vals
        if l > 3600 and c > 3600 and r > 3600: return "STOP"
        if max(vals) < 800: return "LOST"
        if l > 3000 and c > 3000 and r < 1500: return "CORNER_LEFT"
        if r > 3000 and c > 3000 and l < 1500: return "CORNER_RIGHT"
        return float(r - l)

    # =========================================================
    # Utils
    # =========================================================
    def initialize_pose(self):
        sx, sy = 0.205, -0.36
        if self.robot_id == "robot2": sx, sy = -0.015, -0.36
        elif self.robot_id == "robot3": sx, sy = -0.235, -0.36
        pose = self.create_pose(sx, sy, 0.0)
        self.navigator.setInitialPose(pose)
        while rclpy.ok():
            try:
                self.tf_buffer.lookup_transform('map', 'base_footprint', rclpy.time.Time())
                return
            except:
                time.sleep(1.0)
                rclpy.spin_once(self, timeout_sec=0.1)

    def get_current_xy(self):
        try:
            t = self.tf_buffer.lookup_transform('map', 'base_footprint', rclpy.time.Time())
            return (t.transform.translation.x, t.transform.translation.y)
        except: return (0.0, 0.0)

    def create_pose(self, x, y, yaw_rad):
        pose = PoseStamped()
        pose.header.frame_id = 'map'
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x, pose.pose.position.y = float(x), float(y)
        q = tf_transformations.quaternion_from_euler(0, 0, yaw_rad)
        pose.pose.orientation.x, pose.pose.orientation.y, pose.pose.orientation.z, pose.pose.orientation.w = q
        return pose

    def rotate_precision(self, target_yaw_rad):
        self.navigator.clearAllCostmaps() 
        cmd = Twist()
        while rclpy.ok():
            try:
                t = self.tf_buffer.lookup_transform('map', 'base_footprint', rclpy.time.Time())
                q = t.transform.rotation
                _, _, cyaw = tf_transformations.euler_from_quaternion([q.x, q.y, q.z, q.w])
            except: time.sleep(0.1); continue
            err = target_yaw_rad - cyaw
            err = math.atan2(math.sin(err), math.cos(err))
            if abs(err) < 0.017: self.cmd_pub.publish(Twist()); break
            vel = max(min(2.0 * err, 0.85), -0.85)
            if abs(vel) < 0.2: vel = 0.2 * np.sign(vel)
            cmd.angular.z = vel
            self.cmd_pub.publish(cmd)
            rclpy.spin_once(self, timeout_sec=0.01)
        time.sleep(0.5)

    def get_candidate_wps(self, pos, tolerance=0.1):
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
                dist = math.sqrt((raw_path[i][0]-clean_path[-1][0])**2 + (raw_path[i][1]-clean_path[-1][1])**2)
                if dist > 0.01: clean_path.append(raw_path[i])
        if len(clean_path) < 3: return 0
        turns = 0
        for i in range(len(clean_path) - 2):
            ang1 = math.atan2(clean_path[i+1][1]-clean_path[i][1], clean_path[i+1][0]-clean_path[i][0])
            ang2 = math.atan2(clean_path[i+2][1]-clean_path[i+1][1], clean_path[i+2][0]-clean_path[i+1][0])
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

def main():
    rclpy.init()
    my_id = sys.argv[1] if len(sys.argv) > 1 else "robot1"
    node = PinkyStateMachine(my_id)
    node.run_state_machine() 
    rclpy.shutdown()

if __name__ == '__main__':
    main()