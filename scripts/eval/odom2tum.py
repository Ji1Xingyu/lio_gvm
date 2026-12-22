#!/usr/bin/env python3
import rospy, sys
from nav_msgs.msg import Odometry
f = open(sys.argv[1], 'w')
def cb(m):
    p = m.pose.pose.position; q = m.pose.pose.orientation
    f.write('%.6f %.6f %.6f %.6f %.8f %.8f %.8f %.8f\n' % (m.header.stamp.to_sec(), p.x, p.y, p.z, q.x, q.y, q.z, q.w)); f.flush()
rospy.init_node('odom2tum'); rospy.Subscriber('/Odometry', Odometry, cb, queue_size=10000); rospy.spin()
