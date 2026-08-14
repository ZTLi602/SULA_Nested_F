%%%%%%%%%%%%%%%%%%%% 
clc
clear
close all

%% 1. 参数设置：双平行嵌套阵列与增广嵌套频偏 (ANA)
pos_s = [0, 1, 2, 3, 7, 11]';       % 空间嵌套阵列位置 (以 d=lambda/2 为单位)
pos_f = [0, 1, 2, 3, 10, 17, 24, 31, 38, 42, 43, 44]'; % 12阵元 ANA 嵌套频偏

M = length(pos_s);
F = length(pos_f);
dz = 1;                             % 双平行阵列的 z 轴间距 (dz=1 表示 d=lambda/2)
K = 5;                              % 信源数

theta_t = linspace(10,50,5).';
phi_t = linspace(-20,20,5).';
point = [theta_t, phi_t];
range_true_vals = linspace(500,2000,5).';

% 对真实参数进行排序，方便后续误差计算严格对齐
source = sortrows([point, range_true_vals], [1, 2]);
true_theta = source(:,1);    
true_phi = source(:,2);      
true_range = source(:,3);

L = 1000;                           % 快拍数
f0 = 10e9;
delta_f = 3e4;
c = 3e8;

% 蒙特卡洛仿真参数设置
snr_list = -10:2:10;                % SNR 范围
num_mc = 100;                        % 蒙特卡洛循环次数 (建议设大一点，因为低SNR会剔除很多)
num_snr = length(snr_list);

% 预分配 RMSE 存储空间
RMSE_angle = zeros(1, num_snr);
RMSE_range = zeros(1, num_snr);

%% 2. 预计算阶段 (适配 FDA_2 分块映射逻辑)
% 方向余弦转换
u = sind(true_theta) .* sind(true_phi); % Y轴方向余弦
w = cosd(true_theta);                   % Z轴方向余弦

% 接收信号导向矢量预计算
Afy1 = zeros(M*F, K);
Afy2 = zeros(M*F, K);
for k = 1:K
    AF = exp(1j * 4 * pi * (f0 + delta_f * pos_f) * true_range(k) / c);
    Ay1 = exp(-1j * pi * pos_s * u(k));
    Ay2 = exp(-1j * pi * (pos_s * u(k) + dz * w(k)));
    Afy1(:, k) = kron(AF, Ay1);
    Afy2(:, k) = kron(AF, Ay2);
end

% ---------------- FDA_2 分块映射的预计算 ----------------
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

% BTTB 矩阵宏观索引预计算 (按频偏差分索引)
col_block_idx = (Lf+1) : (2*Lf+1);  
row_block_idx = (Lf+1) : -1 : 1;    
Block_Idx = toeplitz(col_block_idx, row_block_idx); 

% ESPRIT 提取选择矩阵预计算
J1_f = kron([eye(Lf), zeros(Lf, 1)], eye(Ls+1));
J2_f = kron([zeros(Lf, 1), eye(Lf)], eye(Ls+1));
N_f = Lf + 1;
N_s = Ls + 1;
Sel_A1 = kron(eye(N_f), [eye(N_s), zeros(N_s, N_s)]);
Sel_A2 = kron(eye(N_f), [zeros(N_s, N_s), eye(N_s)]);

%% 3. 蒙特卡洛循环开始
disp('===== 开始全子空间重构蒙特卡洛仿真 (ANA 架构 + 阈值剔除) =====');
for snr_idx = 1:num_snr
    snr = snr_list(snr_idx);
    
    % 记录单次 SNR 下的所有误差
    mse_theta_mc = zeros(1, num_mc);
    mse_phi_mc = zeros(1, num_mc);
    mse_range_mc = zeros(1, num_mc);
    
    fprintf('正在处理 SNR = %3d dB... ', snr);
    
    for mc = 1:num_mc
        % A. 生成源信号与加噪观测
        s = (randn(K, L) + 1j * randn(K, L)) / sqrt(2);
        Y1 = awgn(Afy1 * s, snr, 'measured');
        Y2 = awgn(Afy2 * s, snr, 'measured');
        
        % B. 计算四块样本协方差矩阵
        R11 = (Y1 * Y1') / L;  
        R12 = (Y1 * Y2') / L;  
        R21 = (Y2 * Y1') / L;
        R22 = (Y2 * Y2') / L;
        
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
        
        % 频域内的块平均
        for i = 1:num_df
            if cnt_df(i) > 0
                R11_df(:, :, i) = R11_df(:, :, i) / cnt_df(i);
                R12_df(:, :, i) = R12_df(:, :, i) / cnt_df(i);
                R21_df(:, :, i) = R21_df(:, :, i) / cnt_df(i);
                R22_df(:, :, i) = R22_df(:, :, i) / cnt_df(i);
            end
        end
        
        % D. 每个 df 内做空域差分共阵映射 + Toeplitz 补全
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
            
            % 空域冗余平均
            z11 = z11 ./ weight_s;
            z12 = z12 ./ weight_s;
            z21 = z21 ./ weight_s;
            z22 = z22 ./ weight_s;
            
            % 空域 Toeplitz 补全
            T_blocks_11{i} = toeplitz(z11(Ls+1:end).', fliplr(z11(1:Ls+1)));
            T_blocks_12{i} = toeplitz(z12(Ls+1:end).', fliplr(z12(1:Ls+1)));
            T_blocks_21{i} = toeplitz(z21(Ls+1:end).', fliplr(z21(1:Ls+1)));
            T_blocks_22{i} = toeplitz(z22(Ls+1:end).', fliplr(z22(1:Ls+1)));
        end
        
        % E. 构造每个频偏差分 df 的小矩阵 R_ij，并按频率维拼装大方阵 R_total
        Rij_blocks = cell(num_df, 1);
        for i = 1:num_df
            Raa_i = (T_blocks_11{i} + T_blocks_22{i}) / 2;
            Rij_blocks{i} = [Raa_i, T_blocks_12{i}; T_blocks_21{i}, Raa_i];
        end
        
        R_total = cell2mat(Rij_blocks(Block_Idx));
        
        % 强制 R_total 共轭对称，保证鲁棒性
        R_total = (R_total + R_total') / 2; 
        
        % 特征分解与按阵列提取子空间
        [U_all, D_all] = eig(R_total);
        [~, sort_idx] = sort(diag(abs(D_all)), 'descend');
        Us = U_all(:, sort_idx(1:K));
        
        U_A1 = Sel_A1 * Us;
        U_A2 = Sel_A2 * Us;
        
        % F. 全子空间堆叠与流形重构
        % F.1 频率维堆叠 TLS-ESPRIT
        U1_f_all = [J1_f * U_A1; J1_f * U_A2];
        U2_f_all = [J2_f * U_A1; J2_f * U_A2];
        
        % 使用 LS-ESPRIT 求解旋转矩阵 Psi_f
        Psi_f = U1_f_all \ U2_f_all;
        
        % F.2 投影重构虚拟导向矢量
        [V_psi, ~] = eig(Psi_f); 
        A_es1 = U_A1 * V_psi; 
        A_es2 = U_A2 * V_psi; 
        
        % F.3 基于全重构流形的参数提取 (恢复原生 Lag-1 估计方式)
        theta_esti_raw = zeros(K, 1);
        phi_esti_raw = zeros(K, 1);
        range_esti_raw = zeros(K, 1);
        
        for k = 1:K
            Ak1 = reshape(A_es1(:, k), Ls+1, Lf+1);
            Ak2 = reshape(A_es2(:, k), Ls+1, Lf+1);
            
            % 距离提取 (原生相干叠加平滑)
            diff_f = sum(Ak1(:, 2:end) .* conj(Ak1(:, 1:end-1)), 1) + ...
                     sum(Ak2(:, 2:end) .* conj(Ak2(:, 1:end-1)), 1);
            phase_f = angle(sum(diff_f));
            phase_f = mod(phase_f, 2*pi);
            range_esti_raw(k) = phase_f * c / (4 * pi * delta_f);
            
            % 空域 u 提取 (原生相干叠加平滑)
            diff_s = sum(Ak1(2:end, :) .* conj(Ak1(1:end-1, :)), 2) + ...
                     sum(Ak2(2:end, :) .* conj(Ak2(1:end-1, :)), 2);
            u_k = -angle(sum(diff_s)) / pi;
            
            % 跨阵列 w 提取 (阵列2相对阵列1整体相位差)
            diff_z = sum(A_es2(:, k) .* conj(A_es1(:, k)));
            phase_z = angle(diff_z);
            if phase_z > pi/2  
                phase_z = phase_z - 2*pi;  
            end
            w_k = -phase_z / (pi * dz);
            
            % 边界保护
            u_k = max(min(u_k, 1), -1);
            w_k = max(min(w_k, 1), -1);
            sin_theta_sq = max(1 - w_k^2, 0);
            sin_theta = sqrt(sin_theta_sq);
            
            theta_esti_raw(k) = acosd(w_k);
            if sin_theta < 1e-12
                phi_esti_raw(k) = 0;
            else
                phi_esti_raw(k) = asind(max(min(u_k / sin_theta, 1), -1));
            end
        end
        
        % 排序对齐以进行误差计算
        source_esti = sortrows([theta_esti_raw, phi_esti_raw, range_esti_raw], [1, 2]);
        theta_esti = source_esti(:,1);    
        phi_esti = source_esti(:,2);      
        range_esti = source_esti(:,3);
        
        % ---------------- 新增：阈值判定与剔除 ----------------
        err_theta = abs(theta_esti - true_theta);
        err_phi   = abs(phi_esti - true_phi);
        err_range = abs(range_esti - true_range);
        
        % 判断条件：任意源的俯仰角或方位角误差大于 5度，或者距离误差大于 10m
        if any(err_theta > 5) || any(err_phi > 5) || any(err_range > 10)
            % 如果越界，则将该次结果置为 NaN，弃用
            mse_theta_mc(mc) = NaN;
            mse_phi_mc(mc)   = NaN;
            mse_range_mc(mc) = NaN;
        else
            % 如果成功，正常记录 MSE
            mse_theta_mc(mc) = mean(err_theta.^2);
            mse_phi_mc(mc)   = mean(err_phi.^2);
            mse_range_mc(mc) = mean(err_range.^2);
        end
        % -----------------------------------------------------
    end
    
    % G. 计算当前 SNR 下的 RMSE (忽略 NaN)
    MSE_theta_final = mean(mse_theta_mc, 'omitnan');
    MSE_phi_final   = mean(mse_phi_mc, 'omitnan');
    MSE_range_final = mean(mse_range_mc, 'omitnan');
    
    % 统计当前 SNR 下的成功次数与成功率
    success_count = sum(~isnan(mse_theta_mc));
    success_rate = (success_count / num_mc) * 100;
    
    % 如果所有蒙特卡洛全部失败（极低 SNR 下可能发生），赋值 NaN 避免绘图断层
    if success_count == 0
        RMSE_angle(snr_idx) = NaN;
        RMSE_range(snr_idx) = NaN;
        fprintf('完成! 成功率: %5.1f%% (无有效数据计入 RMSE)\n', success_rate);
    else
        % 角度 RMSE: 俯仰角和方位角的 MSE 相加取平均后再开方
        RMSE_angle(snr_idx) = sqrt((MSE_theta_final + MSE_phi_final) / 2);
        % 距离 RMSE: 距离的 MSE 开方
        RMSE_range(snr_idx) = sqrt(MSE_range_final);
        
        fprintf('完成! 成功率: %5.1f%%, Angle RMSE: %.4f, Range RMSE: %.4f\n', ...
                success_rate, RMSE_angle(snr_idx), RMSE_range(snr_idx));
    end
end

%% 4. 绘制折线图
figure;
% 绘制角度 RMSE
semilogy(snr_list, RMSE_angle, '-o', 'LineWidth', 2, 'MarkerSize', 6, 'MarkerFaceColor', 'b');
grid on;
ylim([1e-2, 1e1]); % 根据阈值稍微放宽了一下Y轴显示范围
xlabel('SNR (dB)', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('RMSE of Angle (degree)', 'FontSize', 12, 'FontWeight', 'bold');
title('Angle RMSE vs SNR (Threshold Filtered)', 'FontSize', 14, 'FontWeight', 'bold');
set(gca, 'FontSize', 11, 'LineWidth', 1.2);

% 绘制距离 RMSE
figure;
semilogy(snr_list, RMSE_range, '-s', 'LineWidth', 2, 'MarkerSize', 6, 'MarkerFaceColor', 'r', 'Color', 'r');
grid on;
ylim([1e-1, 1e2]);
xlabel('SNR (dB)', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('RMSE of Range (m)', 'FontSize', 12, 'FontWeight', 'bold');
title('Range RMSE vs SNR (Threshold Filtered)', 'FontSize', 14, 'FontWeight', 'bold');
set(gca, 'FontSize', 11, 'LineWidth', 1.2);