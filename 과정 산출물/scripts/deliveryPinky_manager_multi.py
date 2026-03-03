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
        
        self.battery_sub = self.create_subscription(String, '/battery/present', self.handle_battery, 10)
        self.task_zone_sub = self.create_subscription(String, '/task_zone/arrived', self.handle_task_zone, 10)
        self.arm_done_pub = self.create_publisher(String, '/arm_working/done', 10)
        
        self.locked_edges = {}
        self.locked_nodes = {}
        self.waiting_queues = {}
        self.charging_slots = {1: "robot3", 2: "robot2", 3: "robot1"}
        self.robot_states = {}
        self.robot_batteries = {} 
        
        # =========================================================
        # [수정] 작업 큐: 2곳 이상 가도록 콤마(,)로 묶어서 할당!
        # =========================================================
        self.task_queue = deque(['WP4,WP6', 'WP8,WP4', 'WP6,WP8']) 
        self.assigned_tasks = {}      
        
        self.picking_active = set()
        self.picking_done = set()
        self.packing_active = set()   
        self.packing_done = set()     

        self.get_logger().info("🚦 [V12] 교통 및 로봇팔 관제 가동 (다중 경유 Multi-pick 지원)")

    def get_edge_key(self, wp_a, wp_b):
        wps = sorted([wp_a, wp_b])
        return f"{wps[0]}-{wps[1]}"

    def handle_battery(self, msg):
        try:
            parts = msg.data.split('|')
            robot_id = parts[0]
            battery_val = float(parts[1])
            self.robot_batteries[robot_id] = battery_val
        except: pass

    # =========================================================
    # [수정] 픽업 시 다중 경유 위치(wp)를 받아서 개별 처리
    # =========================================================
    def handle_task_zone(self, msg):
        try:
            parts = msg.data.split('|')
            action = parts[0]
            robot_id = parts[1]
            
            if action == "PICK_READY":
                wp = parts[2] if len(parts) > 2 else "" # 위치 정보 추출
                self.handle_picking_process(robot_id, wp)
            elif action == "PACK_READY":
                self.handle_packing_process(robot_id)
        except Exception as e:
            self.get_logger().error(f"Task Zone Msg Error: {e}")

    def respond_arm_done(self, action, robot_id, extra=""):
        msg = String()
        if extra:
            msg.data = f"{action}|{robot_id}|{extra}"
        else:
            msg.data = f"{action}|{robot_id}"
        self.arm_done_pub.publish(msg)

    def handle_picking_process(self, robot_id, wp):
        # 로봇 ID와 목적지를 합쳐서 고유 작업키 생성 (다중 픽업 오류 방지)
        task_key = f"{robot_id}_{wp}"
        
        if task_key in self.picking_done:
            self.respond_arm_done("PICK_DONE", robot_id, wp)
            return
        if task_key in self.picking_active:
            return 

        self.picking_active.add(task_key)
        self.get_logger().info(f"🏗️ [픽업 작업 지시] {robot_id} -> {wp} 로봇팔 작업")
        
        def picking_job():
            time.sleep(3.0) 
            self.picking_active.remove(task_key)
            self.picking_done.add(task_key)
            self.get_logger().info(f"✅ [픽업 완료] {robot_id} at {wp}")
            self.respond_arm_done("PICK_DONE", robot_id, wp)
            
        threading.Thread(target=picking_job).start()

    def handle_packing_process(self, robot_id):
        if robot_id in self.packing_done:
            self.respond_arm_done("PACK_DONE", robot_id)
            return
        if robot_id in self.packing_active:
            return 

        self.packing_active.add(robot_id)
        self.get_logger().info(f"📦 [패킹 작업 지시] {robot_id} -> 로봇팔에게 패킹 명령 전송")
        
        def packing_job():
            time.sleep(3.0) 
            self.packing_active.remove(robot_id)
            self.packing_done.add(robot_id)
            self.get_logger().info(f"✅ [패킹 완료] {robot_id} -> 운송 로봇 출발 승인")
            self.respond_arm_done("PACK_DONE", robot_id)
            
        threading.Thread(target=packing_job).start()

    def handle_request(self, msg):
        try:
            parts = msg.data.split('|')
            action = parts[0]
            robot_id = parts[1]
            
            if action in ["REQUEST", "RELEASE"]:
                self.handle_navigation_traffic(action, robot_id, parts[2], parts[3])

            elif action == "REPORT_STATE":
                state_num = int(parts[2])
                self.robot_states[robot_id] = state_num
                
                if state_num == 4:
                    self.free_all_locks_for_robot(robot_id)
                
                if state_num == 3:
                    if robot_id in self.assigned_tasks: 
                        del self.assigned_tasks[robot_id] 
                    # 픽업 캐시 초기화 (다음 주문을 위해)
                    keys_to_remove = [k for k in self.picking_done if k.startswith(f"{robot_id}_")]
                    for k in keys_to_remove: self.picking_done.remove(k)
                
                if state_num == 5 and robot_id in self.packing_done:
                    self.packing_done.remove(robot_id) 
                
                self.respond_custom(f"{robot_id}|REPORT_ACK|{state_num}")

            elif action == "RELEASE_SLOT":
                slot_num = int(parts[2])
                if self.charging_slots.get(slot_num) == robot_id:
                    self.charging_slots[slot_num] = None
                    self.get_logger().info(f"🔋 {robot_id} 물리적 이탈 확인 완료. 슬롯 {slot_num} 비움.")
                self.respond_custom(f"{robot_id}|RELEASE_SLOT_ACK|{slot_num}")

            elif action == "REQ_TASK":
                self.handle_task_dispatch(robot_id)
            elif action == "CHECK_PACKING":
                self.handle_check_packing(robot_id)
            elif action == "CHARGING_REQ":
                self.handle_charging_request(robot_id)
            elif action == "CHECK_ADVANCE":
                current_slot = int(parts[2])
                self.handle_check_advance(robot_id, current_slot)

        except Exception as e:
            self.get_logger().error(f"Msg Error: {e}")

    def free_all_locks_for_robot(self, robot_id):
        edges_to_del = [e for e, r in self.locked_edges.items() if r == robot_id]
        nodes_to_del = [n for n, r in self.locked_nodes.items() if r == robot_id]
        
        for e in edges_to_del: del self.locked_edges[e]
        for n in nodes_to_del: 
            del self.locked_nodes[n]
            self.get_logger().info(f"🔓 [노드 안전 반납] {robot_id}가 점유중이던 {n} 해제 완료")
            
        for q in self.waiting_queues.values():
            if robot_id in q: q.remove(robot_id)

    def handle_task_dispatch(self, robot_id):
        if robot_id in self.assigned_tasks:
            wp = self.assigned_tasks[robot_id]
            self.respond_custom(f"{robot_id}|DISPATCH|{wp}")
        else:
            if not self.task_queue:
                self.task_queue.extend(['WP4,WP6', 'WP8,WP4', 'WP6,WP8']) 
            wp = self.task_queue.popleft()
            self.assigned_tasks[robot_id] = wp
            self.get_logger().info(f"📋 [작업할당] {robot_id} -> {wp}")
            self.respond_custom(f"{robot_id}|DISPATCH|{wp}")

    def handle_check_advance(self, robot_id, current_slot):
        target_slot = current_slot + 1
        if target_slot <= 3 and self.charging_slots[target_slot] is None:
            self.charging_slots[target_slot] = robot_id
            self.charging_slots[current_slot] = None
            self.get_logger().info(f"📢 [자동정렬 승인] {robot_id}: {current_slot} -> {target_slot}")
            self.respond_custom(f"{robot_id}|ADVANCE_OK|{target_slot}")
        else:
            self.respond_custom(f"{robot_id}|STAY|{current_slot}")

    def handle_charging_request(self, robot_id):
        for slot in [3, 2, 1]:
            if self.charging_slots[slot] is None:
                self.charging_slots[slot] = robot_id
                self.respond_custom(f"{robot_id}|CHARGING_ASSIGN|{slot}")
                return
        self.respond_custom(f"{robot_id}|CHARGING_WAIT|0")

    def handle_check_packing(self, requestor_id):
        is_busy = any((rid != requestor_id and (state == 3 or state == 4)) for rid, state in self.robot_states.items())
        if is_busy: self.respond_custom(f"{requestor_id}|PACKING_AREA_BUSY|0")
        else: self.respond_custom(f"{requestor_id}|PACKING_AREA_FREE|0")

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
                self.respond_custom(f"{robot_id}|APPROVED|{current_wp}|{next_wp}")
            else:
                if target_node not in self.waiting_queues: self.waiting_queues[target_node] = deque()
                if robot_id not in self.waiting_queues[target_node]: self.waiting_queues[target_node].append(robot_id)
                self.respond_custom(f"{robot_id}|WAIT|{current_wp}|{next_wp}")
                
        elif action == "RELEASE":
            if edge_key in self.locked_edges and self.locked_edges[edge_key] == robot_id:
                del self.locked_edges[edge_key]
            if prev_node in self.locked_nodes and self.locked_nodes[prev_node] == robot_id:
                if prev_node != target_node: del self.locked_nodes[prev_node]
            self.respond_custom(f"{robot_id}|RELEASE_ACK|{current_wp}|{next_wp}")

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