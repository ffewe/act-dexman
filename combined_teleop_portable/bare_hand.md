#  准备工作


### 1. 启动 Dexman 平台

1. 打开平台侧面的红色电源开关
2. 在示教器的弹出窗口点击 login 或 登入 （无需密码）
3. 通过按压急停按钮上的蓝色按钮，将左右手的急停状态解除，之后在示教器上点击清除错误
4. 在示教器中进入启动页面，点击屏幕右下角的启动按钮


### 2. 连接 zed mini 摄像头

通过支持 USB 3.0 的 type-c 线连接至电脑




### 3. 连接 Quest 3 头显

1. 在电脑上运行 `Meta Horizon Link.lnk`
2. 将头显通过专用的 type-c线连接至电脑
3. 带上头显，用手柄确认弹出窗口中的 `Enable` 以及 `allow USB Debugging` 


### 4. 打开 Unity 工程

1. 在电脑上运行 `unity.bat`
2. 在 Unity Hub 中左侧栏选择 `Projects` -> `teleoperation backup`




# 开始遥操作



### 1. 电脑运行 `python .\bare_hand_combined_teleop.py`， 有具体参数可选，见 [BARE_HAND_TELEOP](BARE_HAND_TELEOP.md)， 加上 --record 表示开启记录数据功能



### 3. 点击 Unity 项目中心上方的运行按钮

![alt text](image-1.png)


### 4. 带上头显，双手中指握住按钮开启遥操作，松开即停止， 使用拇指按键控制手的开合角度