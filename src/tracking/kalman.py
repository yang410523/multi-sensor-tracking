import numpy as np

x = np.array([0., 0., 1., 0.5])#状态，拿车子举例子，就是位置和速度
P = np.diag([0.04, 0.04, 0.25, 0.25])#协方差，也就不确定度，越大越不确定
Q = np.diag([0.001, 0.001, 0.01, 0.01])#过程噪声协方差，意外情况带来的额外不确定度
R = np.diag([0.09, 0.09])#观测噪声协方差，测GPS准不准
F = np.array([[1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]], dtype=float)#状态转移矩阵，也即是新位置=旧位置+速度*时间间隔
H = np.array([[1,0,0,0],[0,1,0,0]], dtype=float)#观测矩阵，翻译官，GPS测量的位置，截取前两维
z = np.array([5, 5])#观测值，GPS测量的位置，截取前两维

def kalman_step(x, P, Q, R, F, H, z):
    x1 = F@x
    P1 = F@P@F.T + Q
    y = z-H@x1#GPS测量值与预测值的差值，也就是残差
    S = H@P1@H.T + R#把猜的准不准和GPS测量准不准结合起来，得到一个新的不确定度
    NIS = y.T@np.linalg.inv(S)@y#离谱指数，这个过程是为了判断GPS测量值是否离谱，离谱指数越大，说明GPS测量值越离谱
    if NIS >9.210:
        return  x1, P1, NIS, False 
    else:
        K = P1@H.T@np.linalg.inv(S)#增益
        x2 = x1 + K@y
        P2 = (np.eye(len(x)) - K@H)@P1@(np.eye(len(x)) - K@H).T + K@R@K.T#在K最优时候是等价，但是在数值稳定上容易数值不对称，误差累积出现负方差
        P2 = (P2 + P2.T)/2
        return x2, P2, NIS, True
result = kalman_step(x, P, Q, R, F, H, z)
print(result)
'''
Q5问题是只量测位置 [X,Y][X,Y]，靠哪一项估出速度？初始速度方差设 0 会怎样？
F含有时间,位置差,所以可以推出来速度,但是FPF.T在P1创造了位置速度交叉项0.25,
所以增益K不会为0,y才能修正速度,方差为0就完蛋了,永不修正
'''