clc
clear
close all

%% FDA_m: ESPRIT粗估计结合原始协方差MUSIC坐标搜索
% 先由差分共阵和LS-ESPRIT获得已配对的角度、距离粗估计，再使用
% 原始双平行阵列协方差在粗估计附近依次搜索俯仰角、方位角和距离。

%% 1. 参数设置：双平行嵌套阵列与ANA增广嵌套频偏
pos_s = [0, 1, 2, 3, 7, 11]';
pos_f = [0, 1, 2, 3, 10, 17, 24, 31, 38, 42, 43, 44]';

M = length(pos_s);
F = length(pos_f);
dz = 1;
K = 5;

theta_t = round(linspace(30, 60, K).');
phi_t = round(linspace(-20, 20, K).');
range = round(linspace(500, 4000, K).');

source = sortrows([theta_t, phi_t, range], [1, 2]);
true_theta = source(:, 1);
true_phi = source(:, 2);
true_range = source(:, 3);

snr = 10;
L = 1000;
f0 = 10e9;
delta_f = 3e4;
c = 3e8;
MC = 1;                            % 单次仿真
angle_thresh = 2;
range_thresh = 5;

% MUSIC坐标搜索设置
music_iterations = 3;
theta_half_width = 1;              % 俯仰角搜索半宽 (deg)
phi_half_width = 1;                % 方位角搜索半宽 (deg)
range_half_width = 1;             % 距离搜索半宽 (m)
theta_step = 0.01;                 % 俯仰角搜索步长 (deg)
phi_step = 0.01;                   % 方位角搜索步长 (deg)
range_step = 0.1;                 % 距离搜索步长 (m)
max_unambiguous_range = c / (2 * delta_f);

u = sind(true_theta) .* sind(true_phi);
w = cosd(true_theta);

Ls = max(pos_s);
Lf = max(pos_f);
N_f = Lf + 1;
N_s = Ls + 1;
num_df = 2 * Lf + 1;
num_ds = 2 * Ls + 1;

weight_s = zeros(1, num_ds);
for s1 = 1:M
    for s2 = 1:M
        ds_idx = (pos_s(s1) - pos_s(s2)) + Ls + 1;
        weight_s(ds_idx) = weight_s(ds_idx) + 1;
    end
end

col_block_idx = (Lf + 1):(2 * Lf + 1);
row_block_idx = (Lf + 1):-1:1;
Block_Idx = toeplitz(col_block_idx, row_block_idx);

Sel_A1 = kron(eye(N_f), [eye(N_s), zeros(N_s, N_s)]);
Sel_A2 = kron(eye(N_f), [zeros(N_s, N_s), eye(N_s)]);
J1_f = kron([eye(Lf), zeros(Lf, 1)], eye(N_s));
J2_f = kron([zeros(Lf, 1), eye(Lf)], eye(N_s));

coarse_rmse_angle_mc = nan(MC, 1);
coarse_rmse_range_mc = nan(MC, 1);
rmse_theta_mc = nan(MC, 1);
rmse_phi_mc = nan(MC, 1);
rmse_angle_mc = nan(MC, 1);
rmse_range_mc = nan(MC, 1);
success_flag = false(MC, 1);

%% 2. 接收信号建模
Afy1 = zeros(M * F, K);
Afy2 = zeros(M * F, K);
for k = 1:K
    AF = exp(1j * 4 * pi * (f0 + delta_f * pos_f) * true_range(k) / c);
    Ay1 = exp(-1j * pi * pos_s * u(k));
    Ay2 = exp(-1j * pi * (pos_s * u(k) + dz * w(k)));
    Afy1(:, k) = kron(AF, Ay1);
    Afy2(:, k) = kron(AF, Ay2);
end

%% 3. 蒙特卡洛仿真
for mc = 1:MC
    s = (randn(K, L) + 1j * randn(K, L)) / sqrt(2);
    Y1 = awgn(Afy1 * s, snr, 'measured');
    Y2 = awgn(Afy2 * s, snr, 'measured');

    R11 = (Y1 * Y1') / L;
    R12 = (Y1 * Y2') / L;
    R21 = (Y2 * Y1') / L;
    R22 = (Y2 * Y2') / L;

    % MUSIC直接使用原始双阵列数据构成的协方差矩阵。
    R_raw = [R11, R12; R21, R22];
    R_raw = (R_raw + R_raw') / 2;
    [U_raw, D_raw] = eig(R_raw, 'vector');
    [~, raw_order] = sort(real(D_raw), 'descend');
    Us_raw = U_raw(:, raw_order(1:K));

    %% 4. 按频偏差分分块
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
        rows = (f1 - 1) * M + (1:M);
        for f2 = 1:F
            cols = (f2 - 1) * M + (1:M);
            df_idx = (pos_f(f1) - pos_f(f2)) + Lf + 1;
            R11_df{df_idx} = R11_df{df_idx} + R11(rows, cols);
            R12_df{df_idx} = R12_df{df_idx} + R12(rows, cols);
            R21_df{df_idx} = R21_df{df_idx} + R21(rows, cols);
            R22_df{df_idx} = R22_df{df_idx} + R22(rows, cols);
            cnt_df(df_idx) = cnt_df(df_idx) + 1;
        end
    end

    for i = 1:num_df
        if cnt_df(i) > 0
            R11_df{i} = R11_df{i} / cnt_df(i);
            R12_df{i} = R12_df{i} / cnt_df(i);
            R21_df{i} = R21_df{i} / cnt_df(i);
            R22_df{i} = R22_df{i} / cnt_df(i);
        end
    end

    %% 5. 空域差分共阵映射与Toeplitz补全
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

        T_blocks_11{i} = toeplitz(z11(Ls + 1:end).', fliplr(z11(1:Ls + 1)));
        T_blocks_12{i} = toeplitz(z12(Ls + 1:end).', fliplr(z12(1:Ls + 1)));
        T_blocks_21{i} = toeplitz(z21(Ls + 1:end).', fliplr(z21(1:Ls + 1)));
        T_blocks_22{i} = toeplitz(z22(Ls + 1:end).', fliplr(z22(1:Ls + 1)));
    end

    %% 6. 构造BTTB矩阵并提取ESPRIT信号子空间
    Rij_blocks = cell(num_df, 1);
    for i = 1:num_df
        Raa_i = (T_blocks_11{i} + T_blocks_22{i}) / 2;
        Rij_blocks{i} = [Raa_i, T_blocks_12{i}; T_blocks_21{i}, Raa_i];
    end
    R_total = cell2mat(Rij_blocks(Block_Idx));
    R_total = (R_total + R_total') / 2;

    [U_all, D_all] = eig(R_total);
    [~, sort_idx] = sort(abs(diag(D_all)), 'descend');
    Us = U_all(:, sort_idx(1:K));
    U_A1 = Sel_A1 * Us;
    U_A2 = Sel_A2 * Us;

    U1_f_all = [J1_f * U_A1; J1_f * U_A2];
    U2_f_all = [J2_f * U_A1; J2_f * U_A2];
    Psi_f = U1_f_all \ U2_f_all;
    [V_psi, ~] = eig(Psi_f);
    A_es1 = U_A1 * V_psi;
    A_es2 = U_A2 * V_psi;

    %% 7. ESPRIT粗估计
    coarse_theta = zeros(K, 1);
    coarse_phi = zeros(K, 1);
    coarse_range = zeros(K, 1);

    for k = 1:K
        Ak1 = reshape(A_es1(:, k), N_s, N_f);
        Ak2 = reshape(A_es2(:, k), N_s, N_f);

        diff_f = sum(Ak1(:, 2:end) .* conj(Ak1(:, 1:end - 1)), 1) + ...
                 sum(Ak2(:, 2:end) .* conj(Ak2(:, 1:end - 1)), 1);
        phase_f = mod(angle(sum(diff_f)), 2 * pi);
        coarse_range(k) = phase_f * c / (4 * pi * delta_f);

        diff_s = sum(Ak1(2:end, :) .* conj(Ak1(1:end - 1, :)), 2) + ...
                 sum(Ak2(2:end, :) .* conj(Ak2(1:end - 1, :)), 2);
        u_k = -angle(sum(diff_s)) / pi;

        phase_z = angle(sum(A_es2(:, k) .* conj(A_es1(:, k))));
        if phase_z > 0
            phase_z = phase_z - 2 * pi;
        end
        w_k = -phase_z / (pi * dz);

        u_k = max(min(u_k, 1), -1);
        w_k = max(min(w_k, 1), -1);
        sin_theta = sqrt(max(1 - w_k^2, 0));
        coarse_theta(k) = acosd(w_k);
        if sin_theta < 1e-12
            coarse_phi(k) = 0;
        else
            coarse_phi(k) = asind(max(min(u_k / sin_theta, 1), -1));
        end
    end

    coarse_source = sortrows([coarse_theta, coarse_phi, coarse_range], [1, 2]);
    coarse_angle_error = [coarse_source(:, 1) - true_theta; coarse_source(:, 2) - true_phi];
    coarse_rmse_angle_mc(mc) = sqrt(mean(coarse_angle_error .^ 2));
    coarse_rmse_range_mc(mc) = sqrt(mean((coarse_source(:, 3) - true_range) .^ 2));

    %% 8. MUSIC多次一维迭代搜索
    est_theta = coarse_theta;
    est_phi = coarse_phi;
    est_range = coarse_range;

    for k = 1:K
        theta_k = est_theta(k);
        phi_k = est_phi(k);
        range_k = est_range(k);

        for iter = 1:music_iterations
            theta_grid = bounded_grid(theta_k, theta_half_width, theta_step, 0, 90);
            music_value = zeros(size(theta_grid));
            for idx = 1:numel(theta_grid)
                music_value(idx) = music_spectrum(theta_grid(idx), phi_k, range_k, ...
                    pos_s, pos_f, dz, delta_f, c, Us_raw);
            end
            [~, peak_idx] = max(music_value);
            theta_k = theta_grid(peak_idx);

            phi_grid = bounded_grid(phi_k, phi_half_width, phi_step, -90, 90);
            music_value = zeros(size(phi_grid));
            for idx = 1:numel(phi_grid)
                music_value(idx) = music_spectrum(theta_k, phi_grid(idx), range_k, ...
                    pos_s, pos_f, dz, delta_f, c, Us_raw);
            end
            [~, peak_idx] = max(music_value);
            phi_k = phi_grid(peak_idx);

            range_grid = bounded_grid(range_k, range_half_width, range_step, ...
                0, max_unambiguous_range - range_step);
            music_value = zeros(size(range_grid));
            for idx = 1:numel(range_grid)
                music_value(idx) = music_spectrum(theta_k, phi_k, range_grid(idx), ...
                    pos_s, pos_f, dz, delta_f, c, Us_raw);
            end
            [~, peak_idx] = max(music_value);
            range_k = range_grid(peak_idx);
        end

        est_theta(k) = theta_k;
        est_phi(k) = phi_k;
        est_range(k) = range_k;
    end

    %% 9. 精估计排序与RMSE
    source_esti = sortrows([est_theta, est_phi, est_range], [1, 2]);
    err_theta = source_esti(:, 1) - true_theta;
    err_phi = source_esti(:, 2) - true_phi;
    err_range = source_esti(:, 3) - true_range;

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

%% 10. 统计输出
success_rate = mean(success_flag) * 100;
avg_coarse_angle_rmse = mean(coarse_rmse_angle_mc, 'omitnan');
avg_coarse_range_rmse = mean(coarse_rmse_range_mc, 'omitnan');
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
fprintf(' FDA_m: ESPRIT + MUSIC坐标搜索 (单次仿真, %d轮迭代)\n', music_iterations);
fprintf('======================================================\n');
fprintf('ESPRIT粗估计角度RMSE (deg) = %.6f\n', avg_coarse_angle_rmse);
fprintf('ESPRIT粗估计距离RMSE (m)   = %.6f\n', avg_coarse_range_rmse);
fprintf('MUSIC精估计成功率 (%%)      = %.2f\n', success_rate);
fprintf('平均俯仰角RMSE (deg)        = %.6f\n', avg_theta_rmse);
fprintf('平均方位角RMSE (deg)        = %.6f\n', avg_phi_rmse);
fprintf('平均角度RMSE (deg)          = %.6f\n', avg_angle_rmse);
fprintf('平均距离RMSE (m)            = %.6f\n', avg_range_rmse);

function grid = bounded_grid(center, half_width, step, lower_bound, upper_bound)
    grid_start = max(center - half_width, lower_bound);
    grid_end = min(center + half_width, upper_bound);
    grid = grid_start:step:grid_end;
    if isempty(grid) || grid(end) < grid_end
        grid = [grid, grid_end];
    end
end

function spectrum = music_spectrum(theta, phi, range, pos_s, pos_f, dz, delta_f, c, Us)
    u = sind(theta) * sind(phi);
    w = cosd(theta);

    % f0产生的距离相位对整个导向矢量只是公共相位，可在MUSIC谱中消去。
    AF = exp(1j * 4 * pi * delta_f * pos_f * range / c);
    Ay1 = exp(-1j * pi * pos_s * u);
    Ay2 = exp(-1j * pi * (pos_s * u + dz * w));
    steering = [kron(AF, Ay1); kron(AF, Ay2)];
    steering = steering / norm(steering);

    signal_projection = Us' * steering;
    noise_power = real(1 - signal_projection' * signal_projection);
    spectrum = 1 / max(noise_power, eps);
end
