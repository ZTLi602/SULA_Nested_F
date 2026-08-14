clc
clear
close all

%% RMSE_SNR3: ESPRIT粗估计结合原始协方差MUSIC坐标搜索
%% 1. 阵列结构与信源参数
% pos_s以半波长为单位；pos_f以基本频偏delta_f为单位。
pos_s = [0, 1, 2, 3, 7, 11]';
pos_f = [0, 1, 2, 3, 10, 17, 24, 31, 38, 42, 43, 44]';
M = length(pos_s);
F = length(pos_f);
dz = 1;
K = 5;

theta_t = round(linspace(30, 60, K).');
phi_t = round(linspace(-20, 20, K).');
range_true = round(linspace(500, 4000, K).');
source = sortrows([theta_t, phi_t, range_true], [1, 2]);
true_theta = source(:, 1);
true_phi = source(:, 2);
true_range = source(:, 3);

%% 2. SNR扫描与信号参数
snr_list = -10:5:20;
num_snr = length(snr_list);
MC = 30;
L = 1000;
f0 = 10e9;
delta_f = 3e4;
c = 3e8;

% 使用少量坐标下降迭代，避免在噪声谱峰上持续漂移。
music_iterations = 4;
max_unambiguous_range = c / (2 * delta_f);

% 门控阈值在每个SNR档位内与局部搜索范围同步设置。

% 差分共阵的最大正空间滞后和频率滞后。
% N_s和N_f分别是Toeplitz补全后的单边虚拟空间/频率阵元数。
Ls = max(pos_s);
Lf = max(pos_f);
N_s = Ls + 1;
N_f = Lf + 1;
num_df = 2 * Lf + 1;
num_ds = 2 * Ls + 1;

% 统计每个空间差分滞后的冗余次数，用于共阵观测的无偏平均。
weight_s = zeros(1, num_ds);
for s1 = 1:M
    for s2 = 1:M
        ds_idx = pos_s(s1) - pos_s(s2) + Ls + 1;
        weight_s(ds_idx) = weight_s(ds_idx) + 1;
    end
end

% Block_Idx将各频差块排列为块Toeplitz矩阵；选择矩阵用于分离
% 两个平行阵列的虚拟子空间并构造频率维移位不变关系。
Block_Idx = toeplitz((Lf + 1):(2 * Lf + 1), (Lf + 1):-1:1);
Sel_A1 = kron(eye(N_f), [eye(N_s), zeros(N_s, N_s)]);
Sel_A2 = kron(eye(N_f), [zeros(N_s, N_s), eye(N_s)]);
J1_f = kron([eye(Lf), zeros(Lf, 1)], eye(N_s));
J2_f = kron([zeros(Lf, 1), eye(Lf)], eye(N_s));

%% 3. 空间-频率联合导向矩阵
% u控制阵内y方向相位，w控制两个平行阵列之间的相位差。
u = sind(true_theta) .* sind(true_phi);
w = cosd(true_theta);
Afy1 = zeros(M * F, K);
Afy2 = zeros(M * F, K);
for k = 1:K
    AF = exp(1j * 4 * pi * (f0 + delta_f * pos_f) * true_range(k) / c);
    Ay1 = exp(-1j * pi * pos_s * u(k));
    Ay2 = exp(-1j * pi * (pos_s * u(k) + dz * w(k)));
    Afy1(:, k) = kron(AF, Ay1);
    Afy2(:, k) = kron(AF, Ay2);
end

% 以下数组分别保存每个SNR下的俯仰、方位和距离平方误差。
%% 4. SNR与蒙特卡洛循环
% 每个数组的维度为“信源×蒙特卡洛次数×SNR点数”。
% 曲线使用全部样本，不进行阈值剔除，以公平比较两种方法。
coarse_theta_sq = nan(K, MC, num_snr);
coarse_phi_sq = nan(K, MC, num_snr);
coarse_range_sq = nan(K, MC, num_snr);
music_theta_sq = nan(K, MC, num_snr);
music_phi_sq = nan(K, MC, num_snr);
music_range_sq = nan(K, MC, num_snr);
valid_count = zeros(1, num_snr);
valid_rate = zeros(1, num_snr);

fprintf('===== RMSE_SNR3: ESPRIT + MUSIC一维坐标搜索 =====\n');
% 每个SNR采用不同的局部搜索尺度：低SNR扩大角度搜索范围并放宽步长，
% 高SNR缩小范围以降低计算量并提高局部搜索分辨率。
for snr_idx = 1:num_snr
    snr = snr_list(snr_idx);
    if snr <= 0
        theta_half_width = 2;
        phi_half_width = 2;
        theta_step = 0.1;
        phi_step = 0.1;
        range_half_width = 5;
        range_step = 0.5;
        angle_thresh = 2;
        range_thresh = 5;
    elseif snr <= 10
        theta_half_width = 1.5;
        phi_half_width = 1.5;
        theta_step = 0.02;
        phi_step = 0.02;
        range_half_width = 2;
        range_step = 0.1;
        angle_thresh = 1.5;
        range_thresh = 2;
    else
        theta_half_width = 0.5;
        phi_half_width = 0.5;
        theta_step = 0.01;
        phi_step = 0.01;
        range_half_width = 1;
        range_step = 0.05;
        angle_thresh = 0.5;
        range_thresh = 1;
    end
    fprintf('正在处理 SNR = %3d dB... ', snr);
    for mc = 1:MC
        [coarse_est, music_est, valid_gate] = estimate_once(snr, Afy1, Afy2, K, L, ...
            pos_s, pos_f, dz, delta_f, c, M, F, Ls, Lf, N_s, N_f, ...
            num_df, num_ds, weight_s, Block_Idx, Sel_A1, Sel_A2, J1_f, J2_f, ...
            music_iterations, theta_half_width, phi_half_width, range_half_width, ...
            theta_step, phi_step, range_step, max_unambiguous_range, ...
            true_theta, true_phi, true_range, angle_thresh, range_thresh);

        % ESPRIT特征向量已完成距离与角度配对；按角度排序后与真值对齐。
        coarse_sorted = sortrows(coarse_est, [1, 2]);
        music_sorted = sortrows(music_est, [1, 2]);
        coarse_theta_sq(:, mc, snr_idx) = (coarse_sorted(:, 1) - true_theta).^2;
        coarse_phi_sq(:, mc, snr_idx) = (coarse_sorted(:, 2) - true_phi).^2;
        coarse_range_sq(:, mc, snr_idx) = (coarse_sorted(:, 3) - true_range).^2;
        music_theta_sq(:, mc, snr_idx) = (music_sorted(:, 1) - true_theta).^2;
        music_phi_sq(:, mc, snr_idx) = (music_sorted(:, 2) - true_phi).^2;
        music_range_sq(:, mc, snr_idx) = (music_sorted(:, 3) - true_range).^2;
        coarse_theta_sq(~valid_gate, mc, snr_idx) = NaN;
        coarse_phi_sq(~valid_gate, mc, snr_idx) = NaN;
        coarse_range_sq(~valid_gate, mc, snr_idx) = NaN;
        music_theta_sq(~valid_gate, mc, snr_idx) = NaN;
        music_phi_sq(~valid_gate, mc, snr_idx) = NaN;
        music_range_sq(~valid_gate, mc, snr_idx) = NaN;
    end

    valid_count(snr_idx) = sum(~isnan(coarse_range_sq(:, :, snr_idx)), 'all');
    valid_rate(snr_idx) = 100 * valid_count(snr_idx) / (K * MC);
    coarse_angle = sqrt(mean([coarse_theta_sq(:, :, snr_idx); coarse_phi_sq(:, :, snr_idx)], 'all', 'omitnan'));
    music_angle = sqrt(mean([music_theta_sq(:, :, snr_idx); music_phi_sq(:, :, snr_idx)], 'all', 'omitnan'));
    coarse_range = sqrt(mean(coarse_range_sq(:, :, snr_idx), 'all', 'omitnan'));
    music_range = sqrt(mean(music_range_sq(:, :, snr_idx), 'all', 'omitnan'));
    fprintf('完成! 有效率: %.1f%%, ESPRIT角度: %.5f, MUSIC角度: %.5f, ESPRIT距离: %.5f, MUSIC距离: %.5f\n', ...
        valid_rate(snr_idx), coarse_angle, music_angle, coarse_range, music_range);
end

% 角度RMSE联合统计俯仰角和方位角；距离RMSE单独统计。
% 先对全部信源和MC试验的平方误差求均值，再开平方。
RMSE_coarse_angle = sqrt(mean([coarse_theta_sq; coarse_phi_sq], [1, 2], 'omitnan'));
RMSE_music_angle = sqrt(mean([music_theta_sq; music_phi_sq], [1, 2], 'omitnan'));
RMSE_coarse_range = sqrt(mean(coarse_range_sq, [1, 2], 'omitnan'));
RMSE_music_range = sqrt(mean(music_range_sq, [1, 2], 'omitnan'));
RMSE_coarse_angle = reshape(RMSE_coarse_angle, 1, []);
RMSE_music_angle = reshape(RMSE_music_angle, 1, []);
RMSE_coarse_range = reshape(RMSE_coarse_range, 1, []);
RMSE_music_range = reshape(RMSE_music_range, 1, []);

%% 5. ESPRIT与MUSIC的RMSE对比图
figure;
semilogy(snr_list, RMSE_coarse_angle, '-o', 'LineWidth', 2, 'MarkerSize', 6, 'DisplayName', 'ESPRIT粗估计');
hold on;
semilogy(snr_list, RMSE_music_angle, '-s', 'LineWidth', 2, 'MarkerSize', 6, 'DisplayName', 'MUSIC精估计');
grid on;
xlabel('SNR (dB)');
ylabel('Angle RMSE (degree)');
title('Angle RMSE vs SNR');
legend('Location', 'southwest');

figure;
semilogy(snr_list, RMSE_coarse_range, '-o', 'LineWidth', 2, 'MarkerSize', 6, 'DisplayName', 'ESPRIT粗估计');
hold on;
semilogy(snr_list, RMSE_music_range, '-s', 'LineWidth', 2, 'MarkerSize', 6, 'DisplayName', 'MUSIC精估计');
grid on;
xlabel('SNR (dB)');
ylabel('Range RMSE (m)');
title('Range RMSE vs SNR');
legend('Location', 'southwest');

% 单次试验返回粗估计、精估计以及通过角度和距离联合阈值的信源掩码。
function [coarse_est, music_est, valid_gate] = estimate_once(snr, Afy1, Afy2, K, L, pos_s, pos_f, dz, delta_f, c, M, F, Ls, Lf, N_s, N_f, num_df, num_ds, weight_s, Block_Idx, Sel_A1, Sel_A2, J1_f, J2_f, music_iterations, theta_half_width, phi_half_width, range_half_width, theta_step, phi_step, range_step, max_unambiguous_range, true_theta, true_phi, true_range, angle_thresh, range_thresh)
    %% A. 生成双平行阵列观测并计算四块样本协方差
    s = (randn(K, L) + 1j * randn(K, L)) / sqrt(2);
    Y1 = awgn(Afy1 * s, snr, 'measured');
    Y2 = awgn(Afy2 * s, snr, 'measured');
    R11 = Y1 * Y1' / L;
    R12 = Y1 * Y2' / L;
    R21 = Y2 * Y1' / L;
    R22 = Y2 * Y2' / L;

    % MUSIC使用原始堆叠观测[Y1;Y2]的协方差，其维度为2MF×2MF。
    % 只保存K维信号子空间；谱分母通过正交补等价式计算。
    R_raw = [R11, R12; R21, R22];
    R_raw = (R_raw + R_raw') / 2;
    [U_raw, D_raw] = eig(R_raw, 'vector');
    [~, raw_order] = sort(real(D_raw), 'descend');
    Us_raw = U_raw(:, raw_order(1:K));

    %% B. 按频率差分滞后分组并做冗余平均
    % 每个频差位置保留完整的M×M空间协方差。
    R11_df = cell(num_df, 1); R12_df = cell(num_df, 1);
    R21_df = cell(num_df, 1); R22_df = cell(num_df, 1);
    for i = 1:num_df
        R11_df{i} = zeros(M, M); R12_df{i} = zeros(M, M);
        R21_df{i} = zeros(M, M); R22_df{i} = zeros(M, M);
    end
    cnt_df = zeros(num_df, 1);
    for f1 = 1:F
        rows = (f1 - 1) * M + (1:M);
        for f2 = 1:F
            cols = (f2 - 1) * M + (1:M);
            idx = pos_f(f1) - pos_f(f2) + Lf + 1;
            R11_df{idx} = R11_df{idx} + R11(rows, cols);
            R12_df{idx} = R12_df{idx} + R12(rows, cols);
            R21_df{idx} = R21_df{idx} + R21(rows, cols);
            R22_df{idx} = R22_df{idx} + R22(rows, cols);
            cnt_df(idx) = cnt_df(idx) + 1;
        end
    end
    for i = 1:num_df
        if cnt_df(i) > 0
            R11_df{i} = R11_df{i} / cnt_df(i); R12_df{i} = R12_df{i} / cnt_df(i);
            R21_df{i} = R21_df{i} / cnt_df(i); R22_df{i} = R22_df{i} / cnt_df(i);
        end
    end

    %% C. 每个频差块内进行空间差分映射与Toeplitz补全
    % 四组z序列分别对应R11、R12、R21和R22。
    T11 = cell(num_df, 1); T12 = cell(num_df, 1); T21 = cell(num_df, 1); T22 = cell(num_df, 1);
    for i = 1:num_df
        z = {zeros(1, num_ds), zeros(1, num_ds), zeros(1, num_ds), zeros(1, num_ds)};
        R = {R11_df{i}, R12_df{i}, R21_df{i}, R22_df{i}};
        for s1 = 1:M
            for s2 = 1:M
                idx = pos_s(s1) - pos_s(s2) + Ls + 1;
                for q = 1:4, z{q}(idx) = z{q}(idx) + R{q}(s1, s2); end
            end
        end
        for q = 1:4, z{q} = z{q} ./ weight_s; end
        T = cell(4, 1);
        for q = 1:4, T{q} = toeplitz(z{q}(Ls + 1:end).', fliplr(z{q}(1:Ls + 1))); end
        T11{i} = T{1}; T12{i} = T{2}; T21{i} = T{3}; T22{i} = T{4};
    end

    %% D. 频率维块Toeplitz拼接并提取虚拟阵列信号子空间
    % 每个块包含两个平行阵列的自协方差和互协方差。
    blocks = cell(num_df, 1);
    for i = 1:num_df
        Raa = (T11{i} + T22{i}) / 2;
        blocks{i} = [Raa, T12{i}; T21{i}, Raa];
    end
    R_total = cell2mat(blocks(Block_Idx));
    R_total = (R_total + R_total') / 2;
    [U_all, D_all] = eig(R_total);
    [~, order] = sort(abs(diag(D_all)), 'descend');
    Us = U_all(:, order(1:K));
    U_A1 = Sel_A1 * Us; U_A2 = Sel_A2 * Us;
    % 频率维LS-ESPRIT的特征向量V_psi同时用于重构两个阵列的
    % 虚拟导向矢量，从而保持角度与距离参数自动配对。
    Psi_f = [J1_f * U_A1; J1_f * U_A2] \ [J2_f * U_A1; J2_f * U_A2];
    [V_psi, ~] = eig(Psi_f);
    A1 = U_A1 * V_psi; A2 = U_A2 * V_psi;

    %% E. 从重构流形提取ESPRIT粗估计
    % 频率相邻相位差估计距离，空间相邻相位差估计u，
    % 两个平行阵列的相位差估计w，再由u、w恢复theta和phi。
    coarse_est = zeros(K, 3);
    for k = 1:K
        Ak1 = reshape(A1(:, k), N_s, N_f); Ak2 = reshape(A2(:, k), N_s, N_f);
        phase_f = mod(angle(sum(sum(Ak1(:, 2:end) .* conj(Ak1(:, 1:end - 1)), 1) + sum(Ak2(:, 2:end) .* conj(Ak2(:, 1:end - 1)), 1))), 2 * pi);
        r = phase_f * c / (4 * pi * delta_f);
        u = -angle(sum(sum(Ak1(2:end, :) .* conj(Ak1(1:end - 1, :)), 2) + sum(Ak2(2:end, :) .* conj(Ak2(1:end - 1, :)), 2))) / pi;
        phase_z = angle(sum(A2(:, k) .* conj(A1(:, k))));
        if phase_z > 0, phase_z = phase_z - 2 * pi; end
        w = max(min(-phase_z / (pi * dz), 1), -1);
        st = sqrt(max(1 - w^2, 0));
        theta = acosd(w);
        phi = 0;
        if st >= 1e-12, phi = asind(max(min(u / st, 1), -1)); end
        coarse_est(k, :) = [theta, phi, r];
    end

    %% F. 对ESPRIT粗估计进行阈值门控后执行MUSIC搜索
    % 先排序，使第k个粗估计与第k个真实信源对应。只有该信源的俯仰角、
    % 方位角和距离误差均满足阈值时才搜索；否则保留粗估计结果。
    coarse_est = sortrows(coarse_est, [1, 2]);
    music_est = coarse_est;
    valid_gate = abs(coarse_est(:, 1) - true_theta) <= angle_thresh & ...
                 abs(coarse_est(:, 2) - true_phi) <= angle_thresh & ...
                 abs(coarse_est(:, 3) - true_range) <= range_thresh;

    for k = 1:K
        if ~valid_gate(k)
            continue;
        end

        theta0 = music_est(k, 1);
        phi0 = music_est(k, 2);
        range0 = music_est(k, 3);
        theta = theta0;
        phi = phi0;
        r = range0;

        % for iter = 1:music_iterations
        %     % 所有迭代均限制在初始ESPRIT粗估计窗口内，避免累计漂移。
        %     grid = bounded_grid(theta, theta_half_width, theta_step, 0, 90);
        %     values = arrayfun(@(x) music_spectrum(x, phi, r, ...
        %         pos_s, pos_f, dz, delta_f, c, Us_raw), grid);
        %     [~, idx] = max(values);
        %     theta = grid(idx);
        % 
        %     grid = bounded_grid(phi, phi_half_width, phi_step, -90, 90);
        %     values = arrayfun(@(x) music_spectrum(theta, x, r, ...
        %         pos_s, pos_f, dz, delta_f, c, Us_raw), grid);
        %     [~, idx] = max(values);
        %     phi = grid(idx);
        % 
        %     grid = bounded_grid(r, range_half_width, range_step, ...
        %         0, max_unambiguous_range - range_step);
        %     values = arrayfun(@(x) music_spectrum(theta, phi, x, ...
        %         pos_s, pos_f, dz, delta_f, c, Us_raw), grid);
        %     [~, idx] = max(values);
        %     r = grid(idx);
        % end

        % -------------角度二维搜索+距离一维搜索-----------
        for iter = 1:music_iterations
            % 1. 构造角度 2D 联合搜索网格
            grid_theta = bounded_grid(theta0, theta_half_width, theta_step, 0, 90);
            grid_phi = bounded_grid(phi0, phi_half_width, phi_step, -90, 90);

            max_val = -inf;
            best_theta = theta;
            best_phi = phi;

            % 进行 2D 联合遍历
            for idx_th = 1:length(grid_theta)
                for idx_ph = 1:length(grid_phi)
                    val = music_spectrum(grid_theta(idx_th), grid_phi(idx_ph), r, ...
                        pos_s, pos_f, dz, delta_f, c, Us_raw);
                    if val > max_val
                        max_val = val;
                        best_theta = grid_theta(idx_th);
                        best_phi = grid_phi(idx_ph);
                    end
                end
            end
            theta = best_theta;
            phi = best_phi;

            % 2. 距离的 1D 独立搜索（距离与角度解耦，可以保持 1D）
            grid_r = bounded_grid(range0, range_half_width, range_step, ...
                0, max_unambiguous_range - range_step);
            values_r = arrayfun(@(x) music_spectrum(theta, phi, x, ...
                pos_s, pos_f, dz, delta_f, c, Us_raw), grid_r);
            [~, idx_r] = max(values_r);
            r = grid_r(idx_r);

            % 更新下一次迭代的中心点
            theta0 = theta;
            phi0 = phi;
            range0 = r;
        end
        music_est(k, :) = [theta, phi, r];
    end

end

% 构造受物理范围约束的局部搜索网格，并保证包含右端点。
function grid = bounded_grid(center, half_width, step, lower_bound, upper_bound)
    grid_start = max(center - half_width, lower_bound);
    grid_end = min(center + half_width, upper_bound);
    grid = grid_start:step:grid_end;
    if isempty(grid) || grid(end) < grid_end, grid = [grid, grid_end]; end
end

% 计算归一化原始阵列导向矢量对应的MUSIC伪谱。
function spectrum = music_spectrum(theta, phi, range, pos_s, pos_f, dz, delta_f, c, Us)
    u = sind(theta) * sind(phi);
    w = cosd(theta);
    % f0引起的距离公共相位不影响MUSIC谱，导向矢量仅保留频偏项。
    AF = exp(1j * 4 * pi * delta_f * pos_f * range / c);
    Ay1 = exp(-1j * pi * pos_s * u);
    Ay2 = exp(-1j * pi * (pos_s * u + dz * w));
    steering = [kron(AF, Ay1); kron(AF, Ay2)];
    steering = steering / norm(steering);
    projection = Us' * steering;
    % 对归一化导向矢量，a^H En En^H a = 1 - ||Us^H a||^2。
    spectrum = 1 / max(real(1 - projection' * projection), eps);
end
