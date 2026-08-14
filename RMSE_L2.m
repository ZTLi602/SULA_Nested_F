%%%%%%%%%%%%%%%%%%%% 
clc
clear
close all

%% 1. 参数设置：双平行嵌套阵列与嵌套频偏
pos_s = [0, 1, 2, 3, 7, 11]';       % 嵌套阵列位置 (以 d=lambda/2 为单位)
pos_f = [0, 1, 2, 3, 7, 11, 15]';   % 嵌套频偏位置 (以 delta_f 为单位)
M = length(pos_s);
F = length(pos_f);
dx = 1;                             % 双平行阵列的 x 轴间距 (dx=1 表示 d=lambda/2)
K = 2;                              % 信源数
range_true_vals = [400; 900];         
point = [20, 30; 50, 40];           % [俯仰角 theta, 方位角 phi]

% 对真实参数进行排序，方便后续误差计算严格对齐
source = sortrows([point, range_true_vals], [1, 2]);
true_theta = source(:,1);    
true_phi = source(:,2);      
true_range = source(:,3);

f0 = 10e9;
delta_f = 3e4;
c = 3e8;

%% 修改点 1：固定信噪比，设置快拍数变化范围
snr = 10;                           % 固定 SNR 为 10 dB
L_list = 500:500:5000;              % 快拍数变化范围
num_mc = 200;                       % 蒙特卡洛循环次数 (保证曲线平滑)
num_L = length(L_list);

% 预分配 RMSE 存储空间
RMSE_angle = zeros(1, num_L);
RMSE_range = zeros(1, num_L);

%% 2. 预计算阶段 (保持 3D 矩阵加速逻辑)
% 方向余弦转换
u = sind(true_theta) .* sind(true_phi); % Y轴方向余弦
v = sind(true_theta) .* cosd(true_phi); % X轴方向余弦
w = cosd(true_theta);                   % Z轴方向余弦

% 接收信号导向矢量预计算
Afy1 = zeros(M*F, K);
Afy2 = zeros(M*F, K);
for k = 1:K
    AF = exp(1j * 4 * pi * (f0 + delta_f * pos_f) * true_range(k) / c);
    Ay1 = exp(-1j * pi * pos_s * u(k));
    Ay2 = exp(-1j * pi * (pos_s * u(k) + dx * v(k)));
    Afy1(:, k) = kron(AF, Ay1);
    Afy2(:, k) = kron(AF, Ay2);
end

Ls = max(pos_s); 
Lf = max(pos_f); 
num_df = 2*Lf + 1;
num_ds = 2*Ls + 1;

cnt_df = zeros(num_df, 1);
map_df = zeros(F, F);
for f1 = 1:F
    for f2 = 1:F
        df_idx = (pos_f(f1) - pos_f(f2)) + Lf + 1;
        map_df(f1, f2) = df_idx;
        cnt_df(df_idx) = cnt_df(df_idx) + 1;
    end
end

weight_s = zeros(1, num_ds);
map_ds = zeros(M, M);
for s1 = 1:M
    for s2 = 1:M
        ds_idx = (pos_s(s1) - pos_s(s2)) + Ls + 1;
        map_ds(s1, s2) = ds_idx;
        weight_s(ds_idx) = weight_s(ds_idx) + 1;
    end
end

col_block_idx = (Lf+1) : (2*Lf+1);  
row_block_idx = (Lf+1) : -1 : 1;    
Block_Idx = toeplitz(col_block_idx, row_block_idx); 

J1_f = kron([eye(Lf), zeros(Lf, 1)], eye(Ls+1));
J2_f = kron([zeros(Lf, 1), eye(Lf)], eye(Ls+1));
N_f = Lf + 1;
N_s = Ls + 1;
Sel_A1 = kron(eye(N_f), [eye(N_s), zeros(N_s, N_s)]);
Sel_A2 = kron(eye(N_f), [zeros(N_s, N_s), eye(N_s)]);

%% 3. 蒙特卡洛循环开始 (外层按快拍数 L 循环)
disp('===== 开始全子空间重构蒙特卡洛仿真 (RMSE vs Snapshots) =====');
fprintf('固定 SNR = %d dB\n', snr);

for L_idx = 1:num_L
    L_current = L_list(L_idx);  % 当前循环的快拍数
    
    mse_theta_mc = zeros(1, num_mc);
    mse_phi_mc = zeros(1, num_mc);
    mse_range_mc = zeros(1, num_mc);
    
    fprintf('正在处理 快拍数 L = %4d ... ', L_current);
    
    for mc = 1:num_mc
        % A. 生成源信号与加噪观测 (注意：这里必须使用 L_current)
        s = (randn(K, L_current) + 1j * randn(K, L_current)) / sqrt(2);
        Y1 = awgn(Afy1 * s, snr, 'measured');
        Y2 = awgn(Afy2 * s, snr, 'measured');
        
        % B. 计算四块样本协方差矩阵 (注意：除以 L_current)
        R11 = (Y1 * Y1') / L_current;  
        R12 = (Y1 * Y2') / L_current;  
        R21 = (Y2 * Y1') / L_current;
        R22 = (Y2 * Y2') / L_current;
        
        % C. 按频偏差分 df 分块
        R11_df = zeros(M, M, num_df);
        R12_df = zeros(M, M, num_df);
        R21_df = zeros(M, M, num_df);
        R22_df = zeros(M, M, num_df);
        
        for f1 = 1:F
            rows = (f1-1)*M + (1:M);
            for f2 = 1:F
                cols = (f2-1)*M + (1:M);
                df_idx = map_df(f1, f2);
                
                R11_df(:, :, df_idx) = R11_df(:, :, df_idx) + R11(rows, cols);
                R12_df(:, :, df_idx) = R12_df(:, :, df_idx) + R12(rows, cols);
                R21_df(:, :, df_idx) = R21_df(:, :, df_idx) + R21(rows, cols);
                R22_df(:, :, df_idx) = R22_df(:, :, df_idx) + R22(rows, cols);
            end
        end
        
        for i = 1:num_df
            if cnt_df(i) > 0
                R11_df(:, :, i) = R11_df(:, :, i) / cnt_df(i);
                R12_df(:, :, i) = R12_df(:, :, i) / cnt_df(i);
                R21_df(:, :, i) = R21_df(:, :, i) / cnt_df(i);
                R22_df(:, :, i) = R22_df(:, :, i) / cnt_df(i);
            end
        end
        
        % D. 空域差分共阵映射 + Toeplitz 补全
        T_blocks_11 = cell(num_df, 1);
        T_blocks_12 = cell(num_df, 1);
        T_blocks_21 = cell(num_df, 1);
        T_blocks_22 = cell(num_df, 1);
        
        for i = 1:num_df
            z11 = zeros(1, num_ds);
            z12 = zeros(1, num_ds);
            z21 = zeros(1, num_ds);
            z22 = zeros(1, num_ds);
            
            for s1 = 1:M
                for s2 = 1:M
                    ds_idx = map_ds(s1, s2);
                    z11(ds_idx) = z11(ds_idx) + R11_df(s1, s2, i);
                    z12(ds_idx) = z12(ds_idx) + R12_df(s1, s2, i);
                    z21(ds_idx) = z21(ds_idx) + R21_df(s1, s2, i);
                    z22(ds_idx) = z22(ds_idx) + R22_df(s1, s2, i);
                end
            end
            
            z11 = z11 ./ weight_s;
            z12 = z12 ./ weight_s;
            z21 = z21 ./ weight_s;
            z22 = z22 ./ weight_s;
            
            T_blocks_11{i} = toeplitz(z11(Ls+1:end).', fliplr(z11(1:Ls+1)));
            T_blocks_12{i} = toeplitz(z12(Ls+1:end).', fliplr(z12(1:Ls+1)));
            T_blocks_21{i} = toeplitz(z21(Ls+1:end).', fliplr(z21(1:Ls+1)));
            T_blocks_22{i} = toeplitz(z22(Ls+1:end).', fliplr(z22(1:Ls+1)));
        end
        
        % E. 拼装大方阵 R_total 并特征分解
        Rij_blocks = cell(num_df, 1);
        for i = 1:num_df
            Raa_i = (T_blocks_11{i} + T_blocks_22{i}) / 2;
            Rij_blocks{i} = [Raa_i, T_blocks_12{i}; T_blocks_21{i}, Raa_i];
        end
        R_total = cell2mat(Rij_blocks(Block_Idx));
        
        [U_all, D_all] = eig(R_total);
        [~, sort_idx] = sort(diag(abs(D_all)), 'descend');
        Us = U_all(:, sort_idx(1:K));
        
        U_A1 = Sel_A1 * Us;
        U_A2 = Sel_A2 * Us;
        
        % F. 堆叠重构与参数提取
        U1_f_all = [J1_f * U_A1; J1_f * U_A2];
        U2_f_all = [J2_f * U_A1; J2_f * U_A2];
        Psi_f = U1_f_all \ U2_f_all;
        
        [V_psi, ~] = eig(Psi_f); 
        A_es1 = U_A1 * V_psi; 
        A_es2 = U_A2 * V_psi; 
        
        theta_esti_raw = zeros(K, 1);
        phi_esti_raw = zeros(K, 1);
        range_esti_raw = zeros(K, 1);
        
        for k = 1:K
            Ak1 = reshape(A_es1(:, k), Ls+1, Lf+1);
            Ak2 = reshape(A_es2(:, k), Ls+1, Lf+1);
            
            diff_f = sum(Ak1(:, 2:end) .* conj(Ak1(:, 1:end-1)), 1) + ...
                     sum(Ak2(:, 2:end) .* conj(Ak2(:, 1:end-1)), 1);
            range_esti_raw(k) = angle(sum(diff_f)) * c / (4 * pi * delta_f);
            
            diff_s = sum(Ak1(2:end, :) .* conj(Ak1(1:end-1, :)), 2) + ...
                     sum(Ak2(2:end, :) .* conj(Ak2(1:end-1, :)), 2);
            u_k = -angle(sum(diff_s)) / pi;
            
            diff_x = sum(A_es2(:, k) .* conj(A_es1(:, k)));
            v_k = -angle(diff_x) / (pi * dx);
            
            u_k = max(min(u_k, 1), -1);
            v_k = max(min(v_k, 1), -1);
            sin_theta_sq = min(u_k^2 + v_k^2, 1);
            
            phi_esti_raw(k) = atan2d(u_k, v_k);
            theta_esti_raw(k) = asind(sqrt(sin_theta_sq));
        end
        
        source_esti = sortrows([theta_esti_raw, phi_esti_raw, range_esti_raw], [1, 2]);
        theta_esti = source_esti(:,1);    
        phi_esti = source_esti(:,2);      
        range_esti = source_esti(:,3);
        
        mse_theta_mc(mc) = mean((theta_esti - true_theta).^2);
        mse_phi_mc(mc)   = mean((phi_esti - true_phi).^2);
        mse_range_mc(mc) = mean((range_esti - true_range).^2);
    end
    
    % G. 计算 RMSE
    MSE_theta_final = mean(mse_theta_mc);
    MSE_phi_final = mean(mse_phi_mc);
    
    RMSE_angle(L_idx) = sqrt((MSE_theta_final + MSE_phi_final) / 2);
    RMSE_range(L_idx) = sqrt(mean(mse_range_mc));
    
    fprintf('完成! Angle RMSE: %.4f, Range RMSE: %.4f\n', RMSE_angle(L_idx), RMSE_range(L_idx));
end

%% 4. 绘制折线图
figure;
% 绘制角度 RMSE vs 快拍数
loglog(L_list, RMSE_angle, '-o', 'LineWidth', 2, 'MarkerSize', 6, 'MarkerFaceColor', 'b');
grid on;
ylim([1e-2,1e0]);
xlabel('Number of Snapshots (L)', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('RMSE of Angle (degree)', 'FontSize', 12, 'FontWeight', 'bold');
title('Angle RMSE vs Snapshots (SNR = 10dB)', 'FontSize', 14, 'FontWeight', 'bold');
set(gca, 'FontSize', 11, 'LineWidth', 1.2);

% 绘制距离 RMSE vs 快拍数
figure;
loglog(L_list, RMSE_range, '-s', 'LineWidth', 2, 'MarkerSize', 6, 'MarkerFaceColor', 'r', 'Color', 'r');
grid on;
ylim([1e-1,1e1]);
xlabel('Number of Snapshots (L)', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('RMSE of Range (m)', 'FontSize', 12, 'FontWeight', 'bold');
title('Range RMSE vs Snapshots (SNR = 10dB)', 'FontSize', 14, 'FontWeight', 'bold');
set(gca, 'FontSize', 11, 'LineWidth', 1.2);