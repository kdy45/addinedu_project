#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, Twist
from std_msgs.msg import String, Float32
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
from tf2_ros import Buffer, TransformListener, LookupException, ConnectivityException, ExtrapolationException
import tf_transformations
import math
import networkx as nx
import time
import numpy as np
import sys

try:
    from pinkylib import IR
except ImportError as e:
    print(f"🚨 IR 센서 모듈 임포트 실패: {e}")
    sys.exit(1)

# =========================================================
# [NEW] LED 및 Buzzer 모듈 임포트 추가
# =========================================================
try:
    from pinkylib import LED
except ImportError as e:
    print(f"🚨 LED 모듈 임포트 실패: {e}")

try:
    from pinkylib import Buzzer
except ImportError as e:
    print(f"🚨 Buzzer 모듈 임포트 실패: {e}")
# =========================================================

class PinkyStateMachine(Node):
    def __init__(self, robot_id):
        super().__init__(f'pinky_machine_{robot_id}')
        self.robot_id = robot_id
        
        self.state = 6       
        self.battery = 80.0  
        self.current_job = None 
        self.current_slot_num = 0 
        
        self.stop_spike_count = 0 
        
        self.navigator = BasicNavigator()
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.traffic_pub = self.create_publisher(String, '/traffic/request', 10)
        self.traffic_sub = self.create_subscription(String, '/traffic/response', self.traffic_callback, 10)
        
        self.server_cmd = None 

        self.create_timer(1.0, self.battery_callback)

        try:
            self.ir_sensor = IR()
            self.get_logger().info("✅ IR Sensor Initialized.")
        except Exception:
            self.ir_sensor = None

        # =========================================================
        # [NEW] LED & Buzzer 하드웨어 초기화 및 비동기 타이머 세팅
        # =========================================================
        try:
            self.led = LED()
            self.get_logger().info("✅ LED Initialized.")
        except Exception:
            self.led = None

        try:
            self.buzzer = Buzzer()
            self.buzzer.buzzer_start(freq=500) # 주파수 500으로 시작
            self.buzzer.set_buzzer_duty(0)     # 일단 소리는 끔
            self.get_logger().info("✅ Buzzer Initialized.")
        except Exception:
            self.buzzer = None

        self.indicator_state = 'IDLE'
        self.last_indicator_toggle_time = time.time()
        # 주행 루프를 방해하지 않도록 0.1초마다 상태를 확인하는 백그라운드 타이머 실행
        self.create_timer(0.1, self.indicator_callback)
        # =========================================================
            
        self.STOP_LINE_VAL = 3900  
        self.BASE_SPEED_MPS = 0.06  
        self.KP = 0.035 #이전값 0.042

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

    # =========================================================
    # [NEW] LED 및 부저 상태 제어 콜백 함수
    # =========================================================
    def indicator_callback(self):
        current_time = time.time()
        
        # 1. 운송 중 (State 2) -> 주황색 0.5초 ON, 1초 OFF + 부저 30 동기화
        if self.state == 2:
            # 처음 State 2에 진입했을 때 초기화 (즉시 켜지도록 유도)
            if self.indicator_state not in ['ON', 'OFF']:
                self.indicator_state = 'OFF'
                self.last_indicator_toggle_time = current_time - 1.0 

            if self.indicator_state == 'OFF':
                if current_time - self.last_indicator_toggle_time >= 0.5: # 0.5초 꺼짐 유지 완료
                    if self.led: self.led.fill((255, 160, 0)) # 밝은 주황색
                    if self.buzzer: self.buzzer.set_buzzer_duty(3) # 듀티 3으로 소리 켬
                    self.indicator_state = 'ON'
                    self.last_indicator_toggle_time = current_time
                    
            elif self.indicator_state == 'ON':
                if current_time - self.last_indicator_toggle_time >= 0.75: # 0.75초 켜짐 유지 완료
                    if self.led: self.led.clear()
                    if self.buzzer: self.buzzer.set_buzzer_duty(0) # 소리 끔
                    self.indicator_state = 'OFF'
                    self.last_indicator_toggle_time = current_time
                    
        # 2. 충전 중 (State 6) -> 초록색 항상 켜짐, 소리 없음
        elif self.state == 6:
            if self.indicator_state != 'CHARGING':
                if self.led: self.led.fill((0, 255, 0)) # 초록색
                if self.buzzer: self.buzzer.set_buzzer_duty(0) # 소리 끔
                self.indicator_state = 'CHARGING'
                
        # 3. 그 외 상태 (State 1, 3, 4, 5 등) -> 전부 끔
        else:
            if self.indicator_state != 'IDLE':
                if self.led: self.led.clear()
                if self.buzzer: self.buzzer.set_buzzer_duty(0)
                self.indicator_state = 'IDLE'
    # =========================================================

    def battery_callback(self):
        if self.state == 6:
            self.battery += 3.0
            if self.battery > 100.0: self.battery = 100.0
        else:
            self.battery -= 1.0
            if self.battery < 0.0: self.battery = 0.0

    def traffic_callback(self, msg):
        try:
            parts = msg.data.split('|')
            if parts[0] == self.robot_id:
                self.server_cmd = parts 
        except IndexError:
            pass

    # =========================================================
    # [버그 해결] 고스트 메시지 교차 검증을 도입한 통신 요청 함수
    # =========================================================
    def reliable_request(self, req_str, expected_ack_types, timeout_sec=1.5):
        if isinstance(expected_ack_types, str):
            expected_ack_types = [expected_ack_types]
            
        self.server_cmd = None # 함수 호출 전 수신 버퍼 찌꺼기 무조건 초기화
        
        msg = String()
        msg.data = req_str
        
        req_parts = req_str.split('|')
        req_action = req_parts[0]
        
        while rclpy.ok():
            self.traffic_pub.publish(msg)
            steps = int(max(1, timeout_sec / 0.1))
            for _ in range(steps):
                rclpy.spin_once(self, timeout_sec=0.1)
                
                # 내가 기다리던 유형의 응답이 왔을 때
                if self.server_cmd and self.server_cmd[1] in expected_ack_types:
                    
                    # REQUEST나 RELEASE의 경우 (예: REQUEST|robot2|WP1|WP4)
                    if req_action in ["REQUEST", "RELEASE"]:
                        # 수신된 메시지의 출발지/목적지가 내가 방금 보낸 것과 100% 일치하는지 교차 검증!
                        if len(self.server_cmd) >= 4 and self.server_cmd[2] == req_parts[2] and self.server_cmd[3] == req_parts[3]:
                            res = self.server_cmd
                            self.server_cmd = None
                            return res
                        else:
                            # 큐에 남아있던 과거의 승인/대기 메시지라면 폐기 (무시)
                            self.server_cmd = None 
                    else:
                        # 주행 락(Lock) 이외의 통신은 그대로 리턴
                        res = self.server_cmd
                        self.server_cmd = None
                        return res

    def report_state(self, state_num):
        self.state = state_num
        self.reliable_request(f"REPORT_STATE|{self.robot_id}|{state_num}", "REPORT_ACK")
        print(f"✅ State {state_num} 전환 보고 완료")

    def run_state_machine(self):
        self.navigator.waitUntilNav2Active()
        self.initialize_pose()
        
        self.report_state(6)
        if self.robot_id == "robot1": self.current_slot_num = 3 
        if self.robot_id == "robot2": self.current_slot_num = 2
        if self.robot_id == "robot3": self.current_slot_num = 1
        
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)
            
            if self.state == 1:
                # [해결 3] 히스테리시스 적용: 60.0% 밑으로 떨어져야만 다시 충전하러 감 (핑퐁 방지)
                if self.battery < 60.0:
                    print("⚠️ 배터리 부족. 충전 모드 복귀.")
                    self.report_state(6)
                    continue
                
                if self.current_slot_num != 3:
                    self.report_state(6) 
                    continue
                
                if self.current_job is None:
                    res = self.reliable_request(f"REQ_TASK|{self.robot_id}", "DISPATCH")
                    self.current_job = res[2]
                    print(f"✅ 작업 할당됨! 픽업지: {self.current_job}")
                    # 여기서 current_slot_num을 0으로 덮어쓰지 않고 살려둡니다! (물리적 이탈 판정을 위해)
                    self.report_state(2)
            
            elif self.state == 2:
                print(f"[{self.robot_id}] State 2: 운송 시작")
                cands = self.get_candidate_wps(self.get_current_xy())
                curr_node = cands[0] if cands else "Start_Point"
                
                pickup_pos = self.waypoints[self.current_job]
                arm_target_pos = self.waypoints['WP5'] 
                dx = arm_target_pos[0] - pickup_pos[0]
                dy = arm_target_pos[1] - pickup_pos[1]
                target_yaw_deg = math.degrees(math.atan2(dy, dx)) - 180
                
                # is_leaving_slot=True 옵션을 켜서, 첫 웨이포인트(안전 구역) 도달 시 슬롯을 반납하게 함
                self.navigate_segment(curr_node, self.current_job, target_yaw_deg, is_leaving_slot=True)
                print("픽업존 도착")
                time.sleep(3.0)
                
                self.navigate_segment(self.current_job, 'WP3', 180.0) # 하차지로 이동할 때는 False
                self.report_state(3)
                
            elif self.state == 3:
                print(f"[{self.robot_id}] 패킹 구역 확인...")
                while rclpy.ok():
                    res = self.reliable_request(f"CHECK_PACKING|{self.robot_id}", ["PACKING_AREA_FREE", "PACKING_AREA_BUSY"])
                    if res[1] == "PACKING_AREA_FREE": break
                    time.sleep(1.0)

                print(f"[{self.robot_id}] 라인 주행 시작")
                self.search_for_line()
        
                self.report_state(4)
                
            elif self.state == 4:
                self.reliable_request(f"PACKING_START|{self.robot_id}", "PACKING_DONE", timeout_sec=2.0)
                self.report_state(5)

            elif self.state == 5:
                res = self.reliable_request(f"CHARGING_REQ|{self.robot_id}", "CHARGING_ASSIGN")
                assigned_slot = int(res[2])
                print(f">>> {assigned_slot}번 충전소로 이동")
                
                self.current_slot_num = assigned_slot
                self.follow_line(stop_count_target=assigned_slot)
                self.report_state(6)

            elif self.state == 6:
                # 충전 완료 목표치는 80.0 유지
                if self.battery >= 80.0 and self.current_slot_num == 3:
                    self.report_state(1)
                    time.sleep(1.0)
                    continue
                
                if self.current_slot_num < 3:
                    res = self.reliable_request(f"CHECK_ADVANCE|{self.robot_id}|{self.current_slot_num}", ["ADVANCE_OK", "STAY"], timeout_sec=1.5)
                    if res[1] == "ADVANCE_OK":
                        print(f"[{self.robot_id}] 📢 전진 승인 획득!")
                        self.follow_line(stop_count_target=1)
                        self.current_slot_num = int(res[2])
                        print(f"✅ 전진 완료. (현재: {self.current_slot_num}번)")
                    else:
                        time.sleep(1.0) 
                else:
                    time.sleep(1.0)

    # =========================================================
    # [수정] 스마트 연속 주행 (Look-ahead Booking & Preemption) 적용
    # =========================================================
    def navigate_segment(self, start_node, target_node, yaw_deg, is_leaving_slot=False):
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
        
        next_lock_acquired = False
        last_lookahead_time = 0.0
        
        for i, next_wp_name in enumerate(full_route):
            next_pos = self.waypoints[next_wp_name]
            
            # 1. 노드 락 요청 (사전 예약으로 이미 획득한 상태가 아닐 때만)
            if not next_lock_acquired:
                self.request_access(curr_node_name, next_wp_name)
            
            next_lock_acquired = False # 초기화
            
            dx, dy = next_pos[0] - curr_pos[0], next_pos[1] - curr_pos[1]
            path_yaw = math.atan2(dy, dx)

            # 2. [사용자 아이디어 적용] 직선이면 돌지 않고 패스, 코너면 돌고 출발!
            curr_yaw = self.get_current_yaw()
            angle_diff = abs((path_yaw - curr_yaw + math.pi) % (2 * math.pi) - math.pi)
            if angle_diff > 0.8: # 약 45도 이상 차이나면 코너로 간주
                self.rotate_precision(path_yaw)

            # 3. Nav2 이동 명령
            if next_wp_name == target_node:
                final_yaw = math.radians(yaw_deg)
            else:
                final_yaw = path_yaw

            pose = self.create_pose(next_pos[0], next_pos[1], final_yaw)
            self.navigator.goToPose(pose)
            
            preempted_straight = False
            next_next_wp_name = full_route[i+1] if i+1 < len(full_route) else None
            
            while not self.navigator.isTaskComplete(): 
                rclpy.spin_once(self, timeout_sec=0.01)
                
                # 4. Look-ahead 예약 (목적지까지 0.3m 남았을 때 다음 경로 탐색)
                if next_next_wp_name and not next_lock_acquired:
                    cx, cy = self.get_current_xy()
                    dist_to_next = math.sqrt((next_pos[0] - cx)**2 + (next_pos[1] - cy)**2)
                    
                    if dist_to_next < 0.30:
                        current_time = time.time()
                        if current_time - last_lookahead_time > 0.5: # 0.5초 주기로 서버에 예약 찔러보기
                            last_lookahead_time = current_time
                            
                            # 서버에 대기 없이 0.3초만 응답을 기다려봄
                            res = self.reliable_request(f"REQUEST|{self.robot_id}|{next_wp_name}|{next_next_wp_name}", ["APPROVED", "WAIT"], timeout_sec=0.3)
                            
                            if res and res[1] == "APPROVED":
                                next_lock_acquired = True
                                
                                # 다음 경로가 직선인지 코너인지 판별
                                next_next_pos = self.waypoints[next_next_wp_name]
                                ndx, ndy = next_next_pos[0] - next_pos[0], next_next_pos[1] - next_pos[1]
                                next_path_yaw = math.atan2(ndy, ndx)
                                
                                path_diff = abs((next_path_yaw - path_yaw + math.pi) % (2 * math.pi) - math.pi)
                                
                                if path_diff < 0.8: # 직선 구간이면 멈추지 않고 즉시 목표 덮어쓰기! (연속 주행)
                                    print(f"[{self.robot_id}] 🚀 연속 주행 발동! ({next_wp_name} 무정차 패스 -> {next_next_wp_name})")
                                    self.navigator.cancelTask()
                                    preempted_straight = True
                                    break # 현재 주행 루프를 깨고 다음 for문(목적지)으로 즉시 점프
                                else:
                                    print(f"[{self.robot_id}] 🔄 코너 진입 예약 (안전을 위해 정지 후 턴 수행)")
                
            # 5. 도착 처리 (정상 도착했거나, 직선 연속 주행으로 조기 탈출한 경우)
            if self.navigator.getResult() == TaskResult.SUCCEEDED or preempted_straight:
                
                # 최종 목적지 도착 시 주차 방향 한 번 더 교정
                if next_wp_name == target_node and not preempted_straight:
                    curr_yaw = self.get_current_yaw()
                    target_angle_diff = abs((final_yaw - curr_yaw + math.pi) % (2 * math.pi) - math.pi)
                    if target_angle_diff > 0.05:
                        self.rotate_precision(final_yaw)

                self.release_access(curr_node_name, next_wp_name)
                
                if is_leaving_slot and i == 0 and self.current_slot_num != 0:
                    print(f"[{self.robot_id}] 첫 안전 웨이포인트({next_wp_name}) 도달! 슬롯 {self.current_slot_num}번 확실히 반납.")
                    self.reliable_request(f"RELEASE_SLOT|{self.robot_id}|{self.current_slot_num}", "RELEASE_SLOT_ACK")
                    self.current_slot_num = 0 
                    
                curr_node_name = next_wp_name
                curr_pos = next_pos
            else: return
            
    def request_access(self, curr, next_n):
        while rclpy.ok():
            res = self.reliable_request(f"REQUEST|{self.robot_id}|{curr}|{next_n}", ["APPROVED", "WAIT"], timeout_sec=1.0)
            if res[1] == "APPROVED": return
            time.sleep(0.5)

    def release_access(self, prev, curr):
        self.reliable_request(f"RELEASE|{self.robot_id}|{prev}|{curr}", "RELEASE_ACK")

    # =========================================================
    # [NEW] 라인 탐색 로직 (Search Mode)
    # =========================================================
    def check_line_found(self):
        """센서 중 하나라도 3000 이상이면 라인 발견으로 간주"""
        if not self.ir_sensor: return False
        vals = self.ir_sensor.read_ir()
        if not vals: return False
        return max(vals) >= 3000

    def turn_and_search(self, target_yaw_rad):
        """지정된 각도만큼 회전하며 라인 탐색"""
        cmd = Twist()
        
        # 현재 각도 확인
        start_yaw = self.get_current_yaw()
        if start_yaw is None: return False
        
        target_yaw = start_yaw + target_yaw_rad
        # 각도 정규화 (-pi ~ pi)
        target_yaw = math.atan2(math.sin(target_yaw), math.cos(target_yaw))
        
        # 회전 방향 결정
        diff = target_yaw - start_yaw
        diff = math.atan2(math.sin(diff), math.cos(diff))
        turn_speed = 0.5 if diff > 0 else -0.5
        
        print(f"🔍 라인 탐색 중... (목표: {math.degrees(target_yaw):.1f}도)")
        
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.01)
            
            # 1. 라인 체크
            if self.check_line_found():
                self.cmd_pub.publish(Twist()) # 정지
                print("✅ 라인 발견! 트레이싱 시작.")
                self.follow_line(flag="first_spot")

                return True
            
            # 2. 현재 각도 체크
            curr_yaw = self.get_current_yaw()
            if curr_yaw is None: continue
            
            err = target_yaw - curr_yaw
            err = math.atan2(math.sin(err), math.cos(err))
            
            # 목표 각도 도달 시 종료
            if abs(err) < 0.05:
                break
                
            cmd.angular.z = turn_speed
            self.cmd_pub.publish(cmd)
            
        self.cmd_pub.publish(Twist()) # 탐색 실패 시 일단 정지
        return False

    def search_for_line(self):
        """WP3 도착 후 라인이 없으면 좌우로 탐색"""
        if self.check_line_found():
            print("👌 이미 라인 위에 있음.")
            self.follow_line()
            return

        print("⚠️ 라인 이탈 감지. 탐색 모드 시작.")
        
        # 1. 오른쪽 45도 탐색
        if self.turn_and_search(math.radians(90)): return

        # 2. (못 찾으면) 왼쪽 90도 탐색 (= 원래 위치 기준 좌측 45도)
        if self.turn_and_search(math.radians(-180)): return
        
        # 3. (그래도 못 찾으면) 다시 중앙 복귀 (선택 사항)
        print("❌ 라인 탐색 실패. 제자리 대기.")

    def get_current_yaw(self):
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.01)
            try:
                t = self.tf_buffer.lookup_transform('map', 'base_footprint', rclpy.time.Time())
                q = t.transform.rotation
                _, _, yaw = tf_transformations.euler_from_quaternion([q.x, q.y, q.z, q.w])
                return yaw
            except: 
                time.sleep(0.05)
                continue

    # =========================================================
    # 스마트 라인 트레이싱
    # =========================================================
    def get_line_error(self):
        if not self.ir_sensor: return "LOST"
        vals = self.ir_sensor.read_ir()
        if not vals: return "LOST"
        
        l, c, r = vals
        
        if l > self.STOP_LINE_VAL and c > self.STOP_LINE_VAL and r > self.STOP_LINE_VAL: 
            self.stop_spike_count += 1
            if self.stop_spike_count >= 10:
                return "STOP"
            else:
                return 0.0 
        else:
            self.stop_spike_count = 0 

        if max(vals) < 800: 
            self.stop_spike_count = 0
            return "LOST"
            
        return float(l - r)
        
    def follow_line(self, stop_count_target=1, flag = "until_stop"):
        detected = 0
        cmd = Twist()
        
        on_stop_line = True 
        has_cleared_initial_stop = False 
        white_line_count = 0 
        
        print(f"🏁 라인 주행 시작 (목표 정지선: {stop_count_target}개)")

        if flag == "until_stop":
            while rclpy.ok():
                rclpy.spin_once(self, timeout_sec=0.03)
                err = self.get_line_error()
                
                if err == "STOP":
                    white_line_count = 0 
                    if has_cleared_initial_stop:
                        if not on_stop_line:
                            detected += 1
                            on_stop_line = True
                            print(f"🛑 정지선 감지! ({detected}/{stop_count_target})")
                            if detected >= stop_count_target:
                                self.cmd_pub.publish(Twist())
                                break
                            
                    cmd.linear.x = self.BASE_SPEED_MPS
                    cmd.angular.z = 0.0
                    self.cmd_pub.publish(cmd)
                    
                elif err == "LOST":
                    self.cmd_pub.publish(Twist()) 
                
                else:
                    white_line_count += 1
                    if white_line_count > 20: 
                        on_stop_line = False 
                        has_cleared_initial_stop = True 
                        
                    abs_err = abs(err)
                    
                    angular = (err * self.KP)
                    angular = max(min(angular, 1.0), -1.0)
                    
                    speed_drop = (abs_err / 2500.0) * (self.BASE_SPEED_MPS * 1.0)
                    cmd.linear.x = max(self.BASE_SPEED_MPS - speed_drop, 0.01)
                    cmd.angular.z = angular
                        
                    self.cmd_pub.publish(cmd)

        elif flag == "first_spot":
            while rclpy.ok():
                rclpy.spin_once(self, timeout_sec=0.03)
                err = self.get_line_error()
    
                if err == "LOST":
                    self.cmd_pub.publish(Twist()) 

                elif err == "STOP":
                    # 라인을 찾은 상태에서 STOP 형태를 밟은 것이므로, 직진하며 중앙을 맞춤
                    cmd.linear.x = self.BASE_SPEED_MPS
                    cmd.angular.z = 0.0
                    self.cmd_pub.publish(cmd)

                else:
                    white_line_count += 1
                    if white_line_count > 20:
                        self.follow_line()
                        break

                    abs_err = abs(err)

                    angular = (err * self.KP)
                    angular = max(min(angular, 1.0), -1.0)

                    speed_drop = (abs_err / 2500.0) * (self.BASE_SPEED_MPS * 1.0)
                    cmd.linear.x = max(self.BASE_SPEED_MPS - speed_drop, 0.01)
                    cmd.angular.z = angular

                    self.cmd_pub.publish(cmd)
                
        time.sleep(0.5)

    # =========================================================
    # Utils
    # =========================================================
    def initialize_pose(self):
        if self.robot_id == "robot1": sx, sy = 0.205, -0.36
        if self.robot_id == "robot2": sx, sy = -0.015, -0.36
        elif self.robot_id == "robot3": sx, sy = -0.235, -0.36
        pose = self.create_pose(sx, sy, 0.0)
        self.navigator.setInitialPose(pose)
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)
            try:
                self.tf_buffer.lookup_transform('map', 'base_footprint', rclpy.time.Time())
                return
            except:
                time.sleep(0.5)

    def get_current_xy(self):
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.01)
            try:
                t = self.tf_buffer.lookup_transform('map', 'base_footprint', rclpy.time.Time())
                return (t.transform.translation.x, t.transform.translation.y)
            except: 
                time.sleep(0.05)
                continue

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
            rclpy.spin_once(self, timeout_sec=0.01)
            try:
                t = self.tf_buffer.lookup_transform('map', 'base_footprint', rclpy.time.Time())
                q = t.transform.rotation
                _, _, cyaw = tf_transformations.euler_from_quaternion([q.x, q.y, q.z, q.w])
            except: 
                time.sleep(0.05)
                continue
                
            err = target_yaw_rad - cyaw
            err = math.atan2(math.sin(err), math.cos(err))
            if abs(err) < 0.017: self.cmd_pub.publish(Twist()); break
            vel = max(min(2.0 * err, 0.85), -0.85)
            if abs(vel) < 0.2: vel = 0.2 * np.sign(vel)
            cmd.angular.z = vel
            self.cmd_pub.publish(cmd)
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