#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from collections import deque
import time
import threading

class AdvancedTrafficManager(Node):
    def __init__(self):
        super().__init__('advanced_traffic_manager')
        
        self.sub = self.create_subscription(String, '/traffic/request', self.handle_request, 10)
        self.pub = self.create_publisher(String, '/traffic/response', 10)
        
        # 1. 자원 관리
        self.locked_edges = {}
        self.locked_nodes = {}
        self.waiting_queues = {}
        self.charging_slots = {1: None, 2: None, 3: None}
        
        # 2. 작업 큐
        self.task_queue = deque(['WP4', 'WP6', 'WP8']) 

        # 3. 로봇 상태 관리
        self.robot_states = {}

        self.get_logger().info("🚦 [ACK 지원] 교통 관제 센터 가동")

    def get_edge_key(self, wp_a, wp_b):
        wps = sorted([wp_a, wp_b])
        return f"{wps[0]}-{wps[1]}"

    def handle_request(self, msg):
        try:
            parts = msg.data.split('|')
            action = parts[0]
            robot_id = parts[1]
            
            # --- [A] 주행 관제 ---
            if action in ["REQUEST", "RELEASE"]:
                self.handle_navigation_traffic(action, robot_id, parts[2], parts[3])

            # --- [B] 충전소 관련 ---
            elif action == "CHARGING_REQ":
                self.handle_charging_request(robot_id)

            # --- [C] 작업 할당 ---
            elif action == "REQ_TASK":
                self.handle_task_dispatch(robot_id)

            # --- [D] 패킹 작업 ---
            elif action == "PACKING_START":
                self.handle_packing_process(robot_id)
            
            # --- [E] 상태 보고 (ACK 추가됨) ---
            elif action == "REPORT_STATE":
                state_num = int(parts[2])
                self.robot_states[robot_id] = state_num
                # [수정] 잘 받았다고 ACK 전송
                self.respond_custom(f"{robot_id}|REPORT_ACK|{state_num}")
                self.get_logger().info(f"ℹ️ {robot_id} State Updated: {state_num} (ACK Sent)")

            # --- [F] 패킹 구역 확인 ---
            elif action == "CHECK_PACKING":
                self.handle_check_packing(robot_id)

        except Exception as e:
            self.get_logger().error(f"Msg Error: {e}")

    # (이하 로직은 이전과 동일)
    def handle_check_packing(self, requestor_id):
        is_busy = False
        for rid, state in self.robot_states.items():
            if rid != requestor_id and state == 4:
                is_busy = True
                break
        
        if is_busy: self.respond_custom(f"{requestor_id}|PACKING_AREA_BUSY|0")
        else: self.respond_custom(f"{requestor_id}|PACKING_AREA_FREE|0")

    def handle_task_dispatch(self, robot_id):
        pickup_wp = self.task_queue[0]
        self.task_queue.rotate(-1)
        self.get_logger().info(f"📋 [작업할당] {robot_id} -> 픽업지: {pickup_wp}")
        self.respond_custom(f"{robot_id}|DISPATCH|{pickup_wp}")

    def handle_packing_process(self, robot_id):
        self.get_logger().info(f"📦 [패킹시작] {robot_id} 작업 대기 중...")
        def packing_job():
            time.sleep(3.0) 
            self.get_logger().info(f"✅ [패킹완료] {robot_id} 작업 종료 신호 전송")
            self.respond_custom(f"{robot_id}|PACKING_DONE|0")
        threading.Thread(target=packing_job).start()

    def handle_navigation_traffic(self, action, robot_id, current_wp, next_wp):
        edge_key = self.get_edge_key(current_wp, next_wp)
        target_node = next_wp
        prev_node = current_wp
        
        if action == "REQUEST":
            edge_free = (edge_key not in self.locked_edges) or (self.locked_edges[edge_key] == robot_id)
            node_free = (target_node not in self.locked_nodes) or (self.locked_nodes[target_node] == robot_id)
            
            queue_ok = True
            if target_node in self.waiting_queues and self.waiting_queues[target_node]:
                if self.waiting_queues[target_node][0] != robot_id: queue_ok = False
            
            if edge_free and node_free and queue_ok:
                self.locked_edges[edge_key] = robot_id
                self.locked_nodes[target_node] = robot_id
                if target_node in self.waiting_queues and robot_id in self.waiting_queues[target_node]:
                    self.waiting_queues[target_node].remove(robot_id)
                self.respond(robot_id, "APPROVED", current_wp, next_wp)
            else:
                if target_node not in self.waiting_queues: self.waiting_queues[target_node] = deque()
                if robot_id not in self.waiting_queues[target_node]: self.waiting_queues[target_node].append(robot_id)
                self.respond(robot_id, "WAIT", current_wp, next_wp)
        elif action == "RELEASE":
            if edge_key in self.locked_edges and self.locked_edges[edge_key] == robot_id:
                del self.locked_edges[edge_key]
            if prev_node in self.locked_nodes and self.locked_nodes[prev_node] == robot_id:
                if prev_node != target_node: del self.locked_nodes[prev_node]

    def handle_charging_request(self, robot_id):
        assigned_slot = None
        for slot in [3, 2, 1]:
            if self.charging_slots[slot] is None:
                assigned_slot = slot
                break
        if assigned_slot:
            self.charging_slots[assigned_slot] = robot_id
            self.respond_custom(f"{robot_id}|CHARGING_ASSIGN|{assigned_slot}")
        else:
            self.respond_custom(f"{robot_id}|CHARGING_WAIT|0")

    def process_slot_move_up(self, freed_slot_idx):
        check_slot = freed_slot_idx - 1
        if check_slot >= 1 and self.charging_slots[check_slot] is not None:
            robot_to_move = self.charging_slots[check_slot]
            self.charging_slots[freed_slot_idx] = robot_to_move
            self.charging_slots[check_slot] = None
            self.get_logger().info(f"📢 [자동정렬] {robot_to_move}: {check_slot}->{freed_slot_idx} 이동")
            self.respond_custom(f"{robot_to_move}|MOVE_UP|1")
            self.process_slot_move_up(check_slot)

    def respond(self, robot_id, status, wp1, wp2):
        self.respond_custom(f"{robot_id}|{status}|{wp1}|{wp2}")

    def respond_custom(self, raw_string):
        msg = String()
        msg.data = raw_string
        self.pub.publish(msg)

def main():
    rclpy.init()
    node = AdvancedTrafficManager()
    rclpy.spin(node)
    rclpy.shutdown()

if __name__ == '__main__':
    main()