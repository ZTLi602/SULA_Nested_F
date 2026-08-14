%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% FDA_2 (双平行嵌套频分阵列) 3D 参数估计 CRB 计算
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
clc;
clear;


%% 1. 阵列与信号参数设置
pos_s = [0, 1, 2, 3, 7, 11]';       % 空域嵌套阵列位置 (以 lambda/2 为单位)
pos_f = [0, 1, 2, 3, 7, 11, 15]';   % 频域嵌套频偏位置 (以 delta_f 为单位)
M = length(pos_s);
F = length(pos_f);
dx = 1;                             % 阵列2的 X 轴平移量
K = 6;                              % 信源数量
L = 2000;                           % 快拍数

% 真实信源参数

theta_deg = [20; 27;50;70;60;40];
phi_deg = [15; 33;40;20;40;10];
r = [400; 1300;1500;1700;1900;2100];

% 转换为弧度
theta = theta_deg * pi / 180;
phi = phi_deg * pi / 180;

f0 = 10e9;                          % 载频
df = 3e4;                           % 频偏步长
c = 3e8;                            % 光速

% 方向余弦
u = sin(theta) .* sin(phi);
v = sin(theta) .* cos(phi);

%% 2. 构造导向矢量 A 及其偏导数矩阵 D
N_total = 2 * M * F;                % 阵列总维数
A = zeros(N_total, K);

D_theta = zeros(N_total, K);
D_phi = zeros(N_total, K);
D_r = zeros(N_total, K);

for k = 1:K
    % 基础子流形
    af = exp(1j * 4 * pi * (f0 + df * pos_f) * r(k) / c);
    ay1 = exp(-1j * pi * pos_s * u(k));
    ay2 = exp(-1j * pi * (pos_s * u(k) + dx * v(k)));
    
    % 联合导向矢量
    a1 = kron(af, ay1);
    a2 = kron(af, ay2);
    A(:, k) = [a1; a2];
    
    % --- 求偏导数 ---
    % 距离 r 的偏导
    daf_dr = 1j * 4 * pi * (f0 + df * pos_f) / c .* af;
    
    % 链式法则中间变量
    du_dtheta = cos(theta(k)) * sin(phi(k));
    du_dphi = sin(theta(k)) * cos(phi(k));
    dv_dtheta = cos(theta(k)) * cos(phi(k));
    dv_dphi = -sin(theta(k)) * sin(phi(k));
    
    % 阵列 1 的空域偏导
    day1_dtheta = -1j * pi * pos_s * du_dtheta .* ay1;
    day1_dphi   = -1j * pi * pos_s * du_dphi .* ay1;
    
    % 阵列 2 的空域偏导
    day2_dtheta = -1j * pi * (pos_s * du_dtheta + dx * dv_dtheta) .* ay2;
    day2_dphi   = -1j * pi * (pos_s * du_dphi + dx * dv_dphi) .* ay2;
    
    % 组合进入 D 矩阵
    D_theta(:, k) = [kron(af, day1_dtheta); kron(af, day2_dtheta)];
    D_phi(:, k)   = [kron(af, day1_dphi);   kron(af, day2_dphi)];
    D_r(:, k)     = [kron(daf_dr, ay1);     kron(daf_dr, ay2)];
end

% 完整的偏导数矩阵 D (维度: 2MF x 3K)
D = [D_theta, D_phi, D_r];

%% 3. 计算噪声子空间投影矩阵
A_H = A';
% (A_H * A) \ A_H 等效于 inv(A_H * A) * A_H
Pi_A_perp = eye(N_total) - A * ((A_H * A) \ A_H);

%% 4. 遍历 SNR 计算 CRB
snr_dB = -10:5:25;
num_snr = length(snr_dB);

crb_theta = zeros(num_snr, K);
crb_phi = zeros(num_snr, K);
crb_r = zeros(num_snr, K);

Rs = eye(K); % 假设信号协方差矩阵为单位阵 (独立信源，功率归一化为1)

for i = 1:num_snr
    % 计算噪声方差
    sigma2 = 10^(-snr_dB(i) / 10);
    
    % 理论协方差矩阵 Ry
    Ry = A * Rs * A_H + sigma2 * eye(N_total);
    inv_Ry = inv(Ry);
    
    % 计算 Fisher 信息矩阵 (FIM)
    % 权重矩阵扩展
    P_ext_sto = kron(ones(3, 3), Rs * A_H * inv_Ry * A * Rs);
    % 随机 CRB 的 FIM 核心公式 (注意 P_ext_sto.' 是转置而不是共轭转置)
    FIM_sto = (2 * L / sigma2) * real((D' * Pi_A_perp * D) .* P_ext_sto.');
    
    % CRB 为 FIM 的逆
    CRB_sto = inv(FIM_sto);
    
    % 提取对角线元素 (方差的理论下界)
    % 参数顺序为: [theta_1..theta_K, phi_1..phi_K, r_1..r_K]
    crb_theta(i, :) = diag(CRB_sto(1:K, 1:K)).';
    crb_phi(i, :)   = diag(CRB_sto(K+1:2*K, K+1:2*K)).';
    crb_r(i, :)     = diag(CRB_sto(2*K+1:3*K, 2*K+1:3*K)).';
end

%% 5. 将方差转换为 RMSE 并绘制曲线
% 弧度转角度，并开方得到 RMSE
rmse_theta_deg = sqrt(crb_theta) * 180 / pi;
rmse_phi_deg = sqrt(crb_phi) * 180 / pi;
rmse_r = sqrt(crb_r);

% 取 K 个信源的平均 RMSE (与蒙特卡洛仿真中的计算方式一致)
rmse_theta_avg = mean(rmse_theta_deg, 2);
rmse_phi_avg = mean(rmse_phi_deg, 2);
rmse_angle_avg = sqrt((rmse_theta_avg.^2 + rmse_phi_avg.^2) / 2);
rmse_r_avg = mean(rmse_r, 2);

% 绘制角度 CRB
figure;
subplot(1, 2, 1);
semilogy(snr_dB, rmse_angle_avg, 'b-o', 'LineWidth', 2, 'MarkerSize', 6);
grid on;
xlabel('SNR (dB)', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('RMSE of Angle (degree)', 'FontSize', 12, 'FontWeight', 'bold');
title('CRB of Angle vs SNR (L=2000)', 'FontSize', 14, 'FontWeight', 'bold');
set(gca, 'FontSize', 11, 'LineWidth', 1.2);

% 绘制距离 CRB
subplot(1, 2, 2);
semilogy(snr_dB, rmse_r_avg, 'r-s', 'LineWidth', 2, 'MarkerSize', 6);
grid on;
xlabel('SNR (dB)', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('RMSE of Range (m)', 'FontSize', 12, 'FontWeight', 'bold');
title('CRB of Range vs SNR (L=2000)', 'FontSize', 14, 'FontWeight', 'bold');
set(gca, 'FontSize', 11, 'LineWidth', 1.2);

% 调整图窗大小
set(gcf, 'Position', [100, 100, 1000, 400]);