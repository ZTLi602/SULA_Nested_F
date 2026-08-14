clc
clear
close all

%% FDA_2: 按频偏分块构造 R_total（每个频偏块含四个子矩阵，且子矩阵保留完整空域信息）
% 核心思想：
% 1) 先对样本协方差按频偏差分 df 分块平均，得到每个 df 对应的空域协方差矩阵 Rxy_df (M×M)；
% 2) 对每个 df 的空域协方差做嵌套阵列差分共阵映射 + Toeplitz 补全，得到虚拟 ULA 空域平滑块 Txy_df ((Ls+1)×(Ls+1))；
% 3) 再在频率维对 {Txy_df} 做块 Toeplitz 拼接得到 R_smooth_xy（BTTB）；
% 4) 组装 R_total 并做（LS-）ESPRIT 提取距离与 DOA。

%% 1. 参数设置：双平行嵌套阵列与 ANA 增广嵌套频偏
pos_s = [0, 1, 2, 3, 7, 11]';       % 嵌套阵列位置 (以 d=lambda/2 为单位)
pos_f = [0, 1, 2, 3, 10, 17, 24, 31, 38, 42, 43, 44]'; % --- 修改点：12阵元 ANA 频偏 ---

M = length(pos_s);
F = length(pos_f);
dz = 1;                             % 双平行阵列的 z 轴间距 (dz=1 表示 d=lambda/2)
K = 4;                              % 信源数

% 真实信源参数
theta_t = round(linspace(30,60,K).');
phi_t = round(linspace(-30,30,K).');
point = [theta_t, phi_t];
range = round(linspace(500,4000,K).');
% K=2;
% point=[20,-15;30,40];
% range=[500;1000];

source = sortrows([point, range], [1, 2]);
true_theta = source(:,1);
true_phi = source(:,2);
true_range = source(:,3);

snr = 10;
L = 1000;                           % 快拍数
f0 = 10e9;
delta_f = 3e4;
c = 3e8;
MC = 20;                           % 蒙特卡洛次数
angle_thresh = 2;                  % 角度误差阈值 (deg)
range_thresh = 10;                 % 距离误差阈值 (m)

% 方向余弦转换
u = sind(true_theta) .* sind(true_phi); % Y轴方向余弦
w = cosd(true_theta);                   % Z轴方向余弦

Ls = max(pos_s);
Lf = max(pos_f);
N_f = Lf + 1;
N_s = Ls + 1;

num_df = 2*Lf + 1;
num_ds = 2*Ls + 1;

% 空域差分冗余权重（与 df 无关）
weight_s = zeros(1, num_ds);
for s1 = 1:M
    for s2 = 1:M
        ds_idx = (pos_s(s1) - pos_s(s2)) + Ls + 1;
        weight_s(ds_idx) = weight_s(ds_idx) + 1;
    end
end

col_block_idx = (Lf+1) : (2*Lf+1);
row_block_idx = (Lf+1) : -1 : 1;
Block_Idx = toeplitz(col_block_idx, row_block_idx);

Sel_A1 = kron(eye(N_f), [eye(N_s), zeros(N_s, N_s)]);
Sel_A2 = kron(eye(N_f), [zeros(N_s, N_s), eye(N_s)]);

J1_f = kron([eye(Lf), zeros(Lf, 1)], eye(N_s));
J2_f = kron([zeros(Lf, 1), eye(Lf)], eye(N_s));

rmse_theta_mc = nan(MC, 1);
rmse_phi_mc = nan(MC, 1);
rmse_angle_mc = nan(MC, 1);
rmse_range_mc = nan(MC, 1);
success_flag = false(MC, 1);
%% 2. 接收信号建模 (双平行嵌套阵列 Y1, Y2)
Afy1 = zeros(M*F, K);
Afy2 = zeros(M*F, K);
for k = 1:K
    AF = exp(1j * 4 * pi * (f0 + delta_f * pos_f) * true_range(k) / c);
    Ay1 = exp(-1j * pi * pos_s * u(k));
    Ay2 = exp(-1j * pi * (pos_s * u(k) + dz * w(k)));
    Afy1(:, k) = kron(AF, Ay1);
    Afy2(:, k) = kron(AF, Ay2);
end
%% 蒙特卡洛循环开始
for mc = 1:MC

    s = (randn(K, L) + 1j * randn(K, L)) / sqrt(2);
    Y1 = awgn(Afy1 * s, snr, 'measured');
    Y2 = awgn(Afy2 * s, snr, 'measured');
    
    %% 3. 四块样本协方差
    R11 = (Y1 * Y1') / L;
    R12 = (Y1 * Y2') / L;
    R21 = (Y2 * Y1') / L;
    R22 = (Y2 * Y2') / L;
    
    %% 4. 按频偏差分 df 分块：每个 df 先得到完整空域协方差 Rxy_df (M×M)
    R11_df = cell(num_df, 1);
    R12_df = cell(num_df, 1);
    R21_df = cell(num_df, 1);
    R22_df = cell(num_df, 1);
    for i = 1:num_df
        R11_df{i} = zeros(M, M);
        R12_df{i} = zeros(M, M);
        R21_df{i} = zeros(M, M);
        R22_df{i} = zeros(M, M);
    end
    cnt_df = zeros(num_df, 1);
    
    for f1 = 1:F
        rows = (f1-1)*M + (1:M);
        for f2 = 1:F
            cols = (f2-1)*M + (1:M);
            df_idx = (pos_f(f1) - pos_f(f2)) + Lf + 1;
            
            R11_df{df_idx} = R11_df{df_idx} + R11(rows, cols);
            R12_df{df_idx} = R12_df{df_idx} + R12(rows, cols);
            R21_df{df_idx} = R21_df{df_idx} + R21(rows, cols);
            R22_df{df_idx} = R22_df{df_idx} + R22(rows, cols);
            cnt_df(df_idx) = cnt_df(df_idx) + 1;
        end
    end
    
    for i = 1:num_df
        if cnt_df(i) > 0 % 防止被除数为0
            R11_df{i} = R11_df{i} / cnt_df(i);
            R12_df{i} = R12_df{i} / cnt_df(i);
            R21_df{i} = R21_df{i} / cnt_df(i);
            R22_df{i} = R22_df{i} / cnt_df(i);
        end
    end
    
    %% 5. 每个 df 内做空域差分共阵映射 + Toeplitz 补全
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
                ds_idx = (pos_s(s1) - pos_s(s2)) + Ls + 1;
                z11(ds_idx) = z11(ds_idx) + R11_df{i}(s1, s2);
                z12(ds_idx) = z12(ds_idx) + R12_df{i}(s1, s2);
                z21(ds_idx) = z21(ds_idx) + R21_df{i}(s1, s2);
                z22(ds_idx) = z22(ds_idx) + R22_df{i}(s1, s2);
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
    
    %% 6. 构造频偏差分小矩阵并按频率维块 Toeplitz 组合 R_total
    Rij_blocks = cell(num_df, 1);
    for i = 1:num_df
        Raa_i = (T_blocks_11{i} + T_blocks_22{i}) / 2;
        Rij_blocks{i} = [Raa_i, T_blocks_12{i}; T_blocks_21{i}, Raa_i];
    end
    R_total = cell2mat(Rij_blocks(Block_Idx));
    R_total = (R_total + R_total') / 2; % 强制对称化
    
    %% 7. 子空间提取与按阵列拆分 (替换 eigenshuffle 为原生 eig)
    [U_all, D_all] = eig(R_total);
    [~, sort_idx] = sort(diag(abs(D_all)), 'descend');
    Us = U_all(:, sort_idx(1:K));
    
    U_A1 = Sel_A1 * Us;
    U_A2 = Sel_A2 * Us;
    
    %% 8. 频率维 LS-ESPRIT 求解 Psi_f，并重构虚拟流形
    U1_f_all = [J1_f * U_A1; J1_f * U_A2];
    U2_f_all = [J2_f * U_A1; J2_f * U_A2];
    
    Psi_f = U1_f_all \ U2_f_all;
    [V_psi, ~] = eig(Psi_f);
    
    A_es1 = U_A1 * V_psi;
    A_es2 = U_A2 * V_psi;
    
    %% 9. 基于全重构流形的参数提取
    est_theta = zeros(K, 1);
    est_phi = zeros(K, 1);
    est_range = zeros(K, 1);
    
    for k = 1:K
        Ak1 = reshape(A_es1(:, k), N_s, N_f);
        Ak2 = reshape(A_es2(:, k), N_s, N_f);
        
        diff_f = sum(Ak1(:, 2:end) .* conj(Ak1(:, 1:end-1)), 1) + ...
                 sum(Ak2(:, 2:end) .* conj(Ak2(:, 1:end-1)), 1);
        phase_f = angle(sum(diff_f));
        phase_f = mod(phase_f, 2*pi);
        est_range(k) = phase_f * c / (4 * pi * delta_f);
        
        diff_s = sum(Ak1(2:end, :) .* conj(Ak1(1:end-1, :)), 2) + ...
                 sum(Ak2(2:end, :) .* conj(Ak2(1:end-1, :)), 2);
        phase_s = angle(sum(diff_s));
        u_k = -phase_s / pi;
        
        diff_z = sum(A_es2(:, k) .* conj(A_es1(:, k)));
        phase_z = angle(diff_z);
        
        if phase_z > 0
            phase_z = phase_z - 2*pi;
        end
        
        w_k = -phase_z / (pi * dz);
        
        u_k = max(min(u_k, 1), -1);
        w_k = max(min(w_k, 1), -1);
        sin_theta_sq = max(1 - w_k^2, 0);
        sin_theta = sqrt(sin_theta_sq);
        est_theta(k) = acosd(w_k);
        if sin_theta < 1e-12
            est_phi(k) = 0;
        else
            est_phi(k) = asind(max(min(u_k / sin_theta, 1), -1));
        end
    end
    
    %% 10. 结果排序并计算单次 RMSE
    source_esti = sortrows([est_theta, est_phi, est_range], [1, 2]);
    err_theta = source_esti(:, 1) - source(:, 1);
    err_phi = source_esti(:, 2) - source(:, 2);
    err_range = source_esti(:, 3) - source(:, 3);
    
    angle_ok = all(abs(err_theta) < angle_thresh) && all(abs(err_phi) < angle_thresh);
    range_ok = all(abs(err_range) < range_thresh);
    
    if angle_ok && range_ok
        success_flag(mc) = true;
        mse_theta = mean(err_theta .^ 2);
        mse_phi = mean(err_phi .^ 2);
        rmse_theta_mc(mc) = sqrt(mse_theta);
        rmse_phi_mc(mc) = sqrt(mse_phi);
        rmse_angle_mc(mc) = sqrt((mse_theta + mse_phi) / 2);
        rmse_range_mc(mc) = sqrt(mean(err_range .^ 2));
    end
end

success_rate = mean(success_flag) * 100;

avg_theta_rmse = mean(rmse_theta_mc(success_flag), 'omitnan');
avg_phi_rmse = mean(rmse_phi_mc(success_flag), 'omitnan');
avg_angle_rmse = mean(rmse_angle_mc(success_flag), 'omitnan');
avg_range_rmse = mean(rmse_range_mc(success_flag), 'omitnan');

if ~any(success_flag)
    avg_theta_rmse = NaN;
    avg_phi_rmse = NaN;
    avg_angle_rmse = NaN;
    avg_range_rmse = NaN;
end

fprintf('\n======================================================\n');
fprintf('  FDA_3 结合 ANA (%d次蒙特卡洛) 成功样本平均 RMSE 结果\n', MC);
fprintf('======================================================\n');
fprintf('成功率 (%%)           = %.2f\n', success_rate);
fprintf('平均俯仰角RMSE (deg) = %.6f\n', avg_theta_rmse);
fprintf('平均方位角RMSE (deg) = %.6f\n', avg_phi_rmse);
fprintf('平均角度RMSE (deg)   = %.6f\n', avg_angle_rmse);
fprintf('平均距离RMSE (m)     = %.6f\n', avg_range_rmse);