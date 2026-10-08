import serial
import rospy
from geometry_msgs.msg import Wrench

def parse_rs485_frame(frame):
    if len(frame) != 12:
        raise ValueError("Invalid frame length")

    header = frame[:2]
    if header != b'\xAA\x55':
        raise ValueError("Invalid frame header")

    sensor_data = frame[2:11]

    fx = int.from_bytes(sensor_data[0:2], byteorder='big', signed=True) / 10.0
    fy = int.from_bytes(sensor_data[2:4], byteorder='big', signed=True) / 10.0
    fz = int.from_bytes(sensor_data[4:6], byteorder='big', signed=True) / 10.0
    mx = int.from_bytes(sensor_data[6:7], byteorder='big', signed=True) / 10.0
    my = int.from_bytes(sensor_data[7:8], byteorder='big', signed=True) / 10.0
    mz = int.from_bytes(sensor_data[8:9], byteorder='big', signed=True) / 10.0

    crc_received = frame[11]
    crc_calculated = calculate_crc8(sensor_data)
    if crc_received != crc_calculated:
        raise ValueError("CRC check failed")

    return {
        'Fx': fx,
        'Fy': fy,
        'Fz': fz,
        'Mx': mx,
        'My': my,
        'Mz': mz,
        'CRC': crc_calculated
    }

def calculate_crc8(data):
    CRC8_POLY = 0x8C
    crc = 0x00

    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 0x01:
                crc = (crc >> 1) ^ CRC8_POLY
            else:
                crc >>= 1

    return crc

def read_rs485_data(serial_port):
    rospy.init_node('rs485_reader', anonymous=True)
    pub = rospy.Publisher('tcp_force_topic', Wrench, queue_size=10)
    with serial.Serial(serial_port, baudrate=230400, bytesize=serial.EIGHTBITS,
                       parity=serial.PARITY_EVEN, stopbits=serial.STOPBITS_ONE, timeout=1) as ser:
        buffer = bytearray()
        rate = rospy.Rate(10)
        while not rospy.is_shutdown():
            buffer.extend(ser.read(12 - len(buffer)))
            print(buffer)
            if len(buffer) == 12:
                print(buffer[0:2])
                if buffer[0:2] == b'\xAA\x55':
                    try:
                        result = parse_rs485_frame(buffer)
                        print("解析结果:", result)
                        wrench_msg = Wrench()
                        # 前三个值为线性力，后三个值为扭矩
                        wrench_msg.force.x = result["Fx"]
                        wrench_msg.force.y = result["Fy"]
                        wrench_msg.force.z = result["Fz"]
                        wrench_msg.torque.x = result["Mx"]
                        wrench_msg.torque.y = result["My"]
                        wrench_msg.torque.z = result["Mz"]
                        pub.publish(wrench_msg)
                        print("wrench_msg:", wrench_msg)
                    except ValueError as e:
                        print("解析错误:", e)
                    finally:
                        buffer.clear()  # 清空缓冲区，等待下一帧数据
                else:
                    print(f"丢弃无效数据: {buffer}")
                    buffer.pop(0)  # 丢弃第一个字节，寻找正确的头部


serial_port = '/dev/left_sri'


read_rs485_data(serial_port)
