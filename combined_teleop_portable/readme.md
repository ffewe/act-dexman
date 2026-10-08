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


### 4. 打开 Unity 工程

1. 在电脑上运行 `unity.bat`
2. 在 Unity Hub 中左侧栏选择 `Projects` -> `teleoperation backup`




# 开始遥操作




### 1. 电脑运行 `python .\bare_hand_combined_teleop.py`， 有具体参数可选，见 [BARE_HAND_COMBINED_TELEOP](BARE_HAND_COMBINED_TELEOP.md)



### 2. 点击 Unity 项目中心上方的运行按钮

![alt text](image-1.png)


### 3. 双手中指按住 grip trigger 开启或结束遥操



# 关闭 dexman 平台


1. 点击右上角的 home 按钮回到主界面，点击手动操作，在中间一栏下侧工作模式选择位置模式
2. 在屏幕右上角选择关机-> 机械臂和示教器 
3. 等待30秒
4. 关闭平台侧面的红色电源开关