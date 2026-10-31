#!/usr/bin/env python

import rospy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_srvs.srv import Trigger, TriggerResponse
import tf_conversions

import math
import threading

from teach_repeat.msg import Goal

import os
import csv
import datetime
import time
from numpy import sin, cos
import numpy as np

# Helper function to create files following a given format
def create_file(path, name, start_time):
    file_path = os.path.expanduser("~") + path + 'log - ' + str(start_time) + '/' + name + ' - ' +\
        str(start_time) + '.csv'
    print("Logging data to: " + file_path)
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    file = open(file_path, 'w', newline='')
    return csv.writer(file, delimiter=',', quotechar='|', quoting=csv.QUOTE_MINIMAL)

def normalise_quaternion(q):
	'''normalise a ROS geometry_msgs/Quaternion so its magnitude is 1'''
	norm = math.sqrt(q.x**2 + q.y**2 + q.z**2 + q.w**2)
	q.x /= norm
	q.y /= norm
	q.z /= norm
	q.w /= norm

def wrapToPi(x):
	return ((x + math.pi) % (2*math.pi)) - math.pi

def subtract_odom(odom, odom_frame_to_subtract):
	odom_frame = tf_conversions.fromMsg(odom.pose.pose)
	subtracted_odom = odom_frame_to_subtract.Inverse() * odom_frame
	odom.pose.pose = tf_conversions.toMsg(subtracted_odom)
	return odom
class drive_to_pose_controller:

	def __init__(self):
		self.setup_parameters()
		self.setup_publishers()
		self.setup_subscribers()


	def setup_parameters(self):
		self.mutex = threading.Lock()
		self.ready = not rospy.get_param('/wait_for_ready', False)
		
		# Core goal parameters (from original controller)
		self.goal_pos = None
		self.goal_theta = None
		self.stop_at_goal = None
		self.max_v = rospy.get_param('~max_v', 0.2)
		self.max_omega = rospy.get_param('~max_omega', 0.93)
		self.min_omega = rospy.get_param('~min_omega', 0.15)
		
		# Sliding mode control parameters
		self.r = 0.09
		
		self.x0 = 0.05
		self.x0_max = 0.15
		self.x0_min = -0.12
		
		self.robot_width = 0.43
		
		c1 = 0.26038 
		c2 = 0.25095
		c3 = -0.00049969
		c4 = 0.99646
		c5 = 0.002629
		c6 = 1.0768
		
		min_c = 1.; max_c = 1.
		
		C1 = [min_c*c1, max_c*c1]
		C2 = [min_c*c2, max_c*c2]
		C3 = [min_c*c3, max_c*c3]
		C4 = [min_c*c4, max_c*c4]
		C5 = [min_c*c5, max_c*c5]
		C6 = [min_c*c6, max_c*c6]
		
		self.C = [c1, c2, c3, c4, c5, c6]
		self.C_min_max = [C1, C2, C3, C4, C5, C6]
		
		self.landa1 = 1.2
		self.landa2 = 2.6
		
		self.k1 = 4.5
		self.k2 = 12.5
		
		self.phi1 = 3.5
		self.phi2 = 2.5

		self.threshold_omega = self.max_omega
		self.threshold_vx = self.max_v
		
		# Enable logging by setting ~enable_logging to true
		self.enable_logging = rospy.get_param('~enable_logging', False)
		self.control_file = None
		
		# Initialize velocity and steering variables
		self.Vx = 0.0
		self.Omega = 0.0
		self.vx_d = self.threshold_vx
		self.vx_dot_d = 0.0
		self.omega_d = self.threshold_omega
		self.omega_dot_d = 0.0
		self.theta_correction = 0
		
		self.zero_odom_offset = None
		self.ii = 0
		
		# Setup logging if enabled
		if self.enable_logging:
			start_time = datetime.datetime.now()
			log_path = "/Documents/ros-log/teach_repeat/control_sliding_mode/"
			self.control_file = create_file(log_path, 'trajectory', start_time)
			# Write the header to the files
			self.control_file.writerow(['Timestamp', 'x_d', 'y_d', 'th d', 'x','y', 
					'th', 'e_x','e_y', 'e_th', 'vx_r', 'omega_r', 'vx', 'omega'])

	def setup_publishers(self):
		self.pub_cmd_vel = rospy.Publisher("cmd_vel", Twist, queue_size=1)

	def setup_subscribers(self):
		if not self.ready:
			self.srv_ready = rospy.Service('ready_controller', Trigger, self.on_ready)
		self.sub_odom = rospy.Subscriber("odom", Odometry, self.process_odom_data, queue_size=1)
		self.sub_goal = rospy.Subscriber("goal", Goal, self.set_goal, queue_size=1)

	def on_ready(self, srv):
		if not self.ready:
			self.ready = True
			return TriggerResponse(success=True)
		else:
			return TriggerResponse(success=False, message="Drive to pose controller already started.")
    
	def sliding_mode_controller(self, ehat_x, ehat_y, ehat_th, vx_d, omega_d, vx_dot_d, omega_dot_d):
		   
		def sat_func(tt):
			if abs(tt) > 1:
				sat = np.sign(tt)
			else:
				sat = tt
			return sat


		def input_vel(x0, x0_min, x0_max, k1, k2, landa1, landa2, phi1, phi2, 
						threshold_vx, threshold_omega, errors, vx_d, omega_d, vx_dot_d, omega_dot_d,
						vx, omega, C, C_min_max):
			
			e1, e2, e3 = errors
			
			c1, c2, c3, c4, c5, c6 = C
			C1, C2, C3, C4, C5, C6 = C_min_max

			
			h1 = (-c5/c2*vx*omega - c6/c2*omega)*e2 + omega*(-omega*e1 + vx_d*sin(e3) - \
				omega_d*x0*cos(e3) + omega*x0 + landa1*e2) - vx*landa1 - (c3/c1*omega**2 - c4/c1*vx) + \
				vx_d*(-(omega_d-omega)*sin(e3) + landa1*cos(e3)) + vx_dot_d*cos(e3) + \
				omega_dot_d*x0*sin(e3) + omega_d*(x0*(omega_d-omega)*cos(e3) + landa1*x0*sin(e3))
				
				
			h1_max = -np.abs((C5[1]/C2[0]*vx*omega + C6[1]/C2[0]*omega)*e2) + \
				np.abs(omega*(-omega*e1 + vx_d*sin(e3) - omega_d*x0_max*cos(e3) + \
				omega*x0_max + landa1*e2)) - np.abs(vx*landa1) - \
				np.abs(C3[1]/C1[0]*omega**2 - C4[1]/C1[0]*vx) + \
				np.abs(vx_d*(-(omega_d-omega)*sin(e3) + landa1*cos(e3))) + np.abs(vx_dot_d*cos(e3)) + \
				np.abs(omega_dot_d*x0_max*sin(e3)) + np.abs(omega_d*(x0_max*(omega_d-omega)*cos(e3) + \
				landa1*x0_max*sin(e3)))
					
				
			h2 = -(omega*e2 + vx_d*cos(e3) + omega_d*x0*sin(e3)- vx)*omega + (x0-e1)*(-c5/c2*vx*omega - \
				c6/c2*omega) + vx_dot_d*sin(e3) + (omega_d-omega)*vx_d*cos(e3) - omega_dot_d*x0*cos(e3) + \
				(omega_d-omega)*omega_d*x0*sin(e3) + landa2*((x0-e1)*omega + vx_d*sin(e3) - \
				omega_d*x0*cos(e3))
					
				
			h2_max2 = (omega*np.abs(e2) + vx_d*cos(e3) + omega_d*x0_max*np.abs(sin(e3)) - vx)*np.abs(omega) + \
				(x0_max-np.abs(e1))*np.abs((-C5[1]/C2[0]*vx*omega - C6[1]/C2[0]*omega)) +\
				vx_dot_d*np.abs(sin(e3)) + \
				np.abs(omega_d-omega)*vx_d*cos(e3) + np.abs(omega_dot_d)*x0_max*cos(e3) + \
				np.abs((omega_d-omega)*omega_d*x0_max*np.abs(sin(e3))) + \
				landa2*((x0_max+np.abs(e1))*omega + vx_d*np.abs(sin(e3)) + np.abs(omega_d*x0_max*cos(e3)))
			
			
			s1 = landa1*e1 + omega*e2 + vx_d*cos(e3) + omega_d*x0*sin(e3) - vx
			s2 = landa2*e2 + omega*(-e1+x0) + vx_d*sin(e3) - omega_d*x0*cos(e3)


			omega_r_eq = -c2 * h2/(x0_min - np.abs(e1))
			omega_r_bar =  - (C2[1] /(x0_min - np.abs(e1)) * (-h2_max2 + k2)) * sat_func(s2/phi2)
			omega_r = omega_r_eq + omega_r_bar

			vx_r_eq = c1 * (h1 + e2 * omega_r_eq/c2)
			vx_r_bar = - (C1[1] * (np.abs(h1_max) + 1/C2[0]*np.abs(e2)*np.abs(omega_r_bar) - k1)) * sat_func(s1/phi1)
			vx_r = vx_r_eq + vx_r_bar
			
			omega_r = threshold_omega * sat_func(omega_r / threshold_omega)
			vx_r = threshold_vx * sat_func(vx_r / threshold_vx)
			
			return vx_r, omega_r

		
		### wheel velocities
		# vx = self.r * (self.wheel_velocity_left + self.wheel_velocity_right) / 2
		vx = self.Vx
		
		# omega = self.r * (-self.wheel_velocity_left + self.wheel_velocity_right) / (self.robot_width)
		omega = self.Omega
		
		### controller
		vx_r, omega_r = input_vel(self.x0, self.x0_min, self.x0_max, self.k1, self.k2, 
		                          self.landa1, self.landa2, self.phi1, self.phi2, 
		      self.threshold_vx, self.threshold_omega, [ehat_x, ehat_y, ehat_th], 
		      vx_d, omega_d, vx_dot_d, omega_dot_d, vx, omega, self.C, self.C_min_max)
		
		
		return vx_r, omega_r, vx, omega
    

	def process_odom_data(self, msg):
		if self.ready:
			self.mutex.acquire()

			self.Vx = msg.twist.twist.linear.x
			self.Omega = msg.twist.twist.angular.z

			if self.goal_pos is None:
				self.mutex.release()
				return
			
			if self.zero_odom_offset is None:
					self.zero_odom_offset = tf_conversions.fromMsg(msg.pose.pose)

			msg = subtract_odom(msg, self.zero_odom_offset)

			current_frame = msg.pose.pose
			x = current_frame.position.x
			y = current_frame.position.y

			normalise_quaternion(current_frame.orientation)
			th = tf_conversions.fromMsg(current_frame).M.GetRPY()[2]

			desired_frame = self.goal_pos
			
			x_d = desired_frame[0]
			y_d = desired_frame[1]
			th_d = self.goal_theta

			# Errors in the robot's frame
			e_x = x_d - x
			e_y = y_d - y

			ehat_x = e_x * cos(th) + e_y * sin(th)
			ehat_y = -e_x * sin(th) + e_y * cos(th)

			if self.theta_correction == 0:
				ehat_th = wrapToPi(th_d - th)
				vx_r, omega_r, vx, omega = self.sliding_mode_controller(ehat_x, ehat_y, ehat_th, 
                                                self.vx_d, self.omega_d, self.vx_dot_d, self.omega_dot_d)
			else:
				ehat_th = wrapToPi(self.theta_correction)
				vx_r, omega_r, vx, omega = self.sliding_mode_controller(ehat_x, ehat_y, ehat_th, 
                                                self.vx_d, 0.1 * ehat_th, self.vx_dot_d, self.omega_dot_d)

			# Check final goal
			if self.stop_at_goal:
				self.goal_pos = None
				vx_r = 0
				omega_r = 0

			self.mutex.release()

			# Send commands to the robot
			motor_command = Twist()
			motor_command.linear.x = vx_r
			motor_command.angular.z = omega_r
			self.pub_cmd_vel.publish(motor_command)
            
			# Log data if enabled
			if self.enable_logging and self.control_file is not None:
				logged_data = [datetime.datetime.now(), x_d, y_d, 
                               th_d, x, y, th, ehat_x, ehat_y, 
                               ehat_th, vx_r, omega_r, vx, omega]
				self.control_file.writerow(logged_data)


	def set_goal(self, msg):
		self.mutex.acquire()
		self.goal_pos = [msg.pose.pose.position.x, msg.pose.pose.position.y, 0]
		self.goal_theta = tf_conversions.fromMsg(msg.pose.pose).M.GetRPY()[2]
		self.stop_at_goal = msg.stop_at_goal.data
		self.mutex.release()

if __name__ == "__main__":
	rospy.init_node("drive_to_pose_controller")
	controller = drive_to_pose_controller()
	rospy.spin()
