% 算全部 用均值
% 校正误差计算方式
clear all; close all; clc;
tic
circle = 500;
snap = 500;
SNR = -10: 5: 40;
lambda = 1; %wave length
d=lambda/2;  
% PP = 6;

azi_ang = [15, 30, 45] ; %-40 -30 -20 -10 
% azimuth_ang(3) = [];
signal_N = length(azi_ang);  %signal number
pit_ang = [40, 50, 60]; %ones(1, signal_N)*90;     %pitch angle
pit_ang = pit_ang(1: signal_N);
%repmat([50 60 40 20], 1, length(azimuth_ang));     %polarization angle
%10: 20: 10 + 20*(signal_N - 1); %ones(1, signal_N)*60;  %polarization phase delay

y_D = [1 2 3 4 8 12] - 1;  %[1 2 3 4 5 6 12 18 24 30] - 1; % [0 1 2 3 8 13 17];
% y_D = [0 1 2  8 13 17];
% length(y_D)*2 = length(y_D)*2;
s1_vec = zeros(length(y_D), signal_N);
s2_vec = zeros(length(y_D), signal_N);
yz_vec = zeros(length(y_D)*2, signal_N);
for ii = 1: signal_N
%     polar_vec = [0   1;
%                  1  0]...
%                 *[cosd( polar_ang(ii) ); sind( polar_ang(ii) )*exp(-1i*polar_phase(ii)*pi/180)];
    s1_vec = exp(-1i*pi*sind( pit_ang(ii) )*sind( azi_ang(ii) )*[y_D]') ;
    s2_vec = exp(-1i*pi*sind( pit_ang(ii) )*sind( azi_ang(ii) )*[y_D]')*...
                   exp(-1i*pi*sind( pit_ang(ii) )*cosd( azi_ang(ii) )) ;
    yz_vec(:, ii) = [s1_vec; s2_vec];
end
%% ===============virtual antenna positions============
posi_exp_y = exp(-y_D')*exp(y_D);
posi_temp_y = log(posi_exp_y);
posi_y = round(posi_temp_y);
% posi(1, 1) = 0;

posi_vec = posi_y(:);
posi_sort_y_temp = sort(posi_vec);
posi_sort = unique(posi_sort_y_temp);
dim = (length(posi_sort) + 1)/2;
d1 = zeros(1, (length(posi_sort) - 1)/2);
d2 = zeros(1, (length(posi_sort) - 1)/2);
for ii = 1: length(posi_sort)
    [row col] = find(posi_y == posi_sort(ii));
    d1(ii) = row(1);
    d2(ii) = col(1);
end
%% ================estimation================
R_x_sort = zeros(length(posi_sort), 1);
R_vir = zeros(dim*2, dim*2);
alpha_esti_1 = zeros(1, signal_N);
azi_esti_1 = zeros(1, signal_N);
pit_esti_1 = zeros(1, signal_N);
polar_ang_esti_1 = zeros(1, signal_N);
polar_ph_esti_1 = zeros(1, signal_N);
alpha_esti_2 = zeros(1, signal_N);
azi_esti_2 = zeros(1, signal_N);
pit_esti_2 = zeros(1, signal_N);
polar_ang_esti_2 = zeros(1, signal_N);
polar_ph_esti_2 = zeros(1, signal_N);
azi_esti_in_1 = zeros(circle, signal_N);
pit_esti_in_1 = zeros(circle, signal_N);
polar_ang_esti_in_1 = zeros(circle, signal_N);
polar_ph_esti_in_1 = zeros(circle, signal_N);
azi_error_1 = zeros(1, length(SNR));
pit_error_1 = zeros(1, length(SNR));
polar_ang_error_1 = zeros(1, length(SNR));
polar_ph_error_1 = zeros(1, length(SNR));

azi_esti_in_2 = zeros(circle, signal_N);
pit_esti_in_2 = zeros(circle, signal_N);
polar_ang_esti_in_2 = zeros(circle, signal_N);
polar_ph_esti_in_2 = zeros(circle, signal_N);
azi_error_2 = zeros(1, length(SNR));
pit_error_2 = zeros(1, length(SNR));
polar_ang_error_2 = zeros(1, length(SNR));
polar_ph_error_2 = zeros(1, length(SNR));
DOA_error_1 = zeros(1, length(SNR));
polar_error_1 = zeros(1, length(SNR));
DOA_error_2 = zeros(1, length(SNR));
polar_error_2 = zeros(1, length(SNR));
for jj = 1: length(SNR)
    SNR(jj)
    snr = sqrt(10^(SNR(jj)/10));
    
    h = waitbar(0,'运行进度') ;
    for kk = 1: circle
    %     kk
        S = (randn(signal_N, snap, 'single')+sqrt(-1)*randn(signal_N, snap, 'single'))/sqrt(2);%signal
    %     snr = sqrt(10^(SNR(1)/10));
        N = 1/snr*(randn(length(y_D)*2, snap, 'single')+sqrt(-1)*randn(length(y_D)*2, snap, 'single'))/sqrt(2); %white Guassian noise

        y = yz_vec*S + N;
        R = y*y'/snap;
        
        for pp = 1: 2
            for qq = 1: 2
                R_1 = R( length(y_D)*(qq - 1) + 1: length(y_D)*qq, length(y_D)*(pp - 1) + 1: length(y_D)*pp ); 
%                 aa = angle(R_1)*180/pi;
%                 R_2 = R_1*exp(-1i*aa(1, 1)*pi/180);
                % rr1 = R_1(:);
                
                for ii = 1: length(d2)
                    R_x_sort(ii, 1) = R_1(d1(ii), d2(ii));
                end
                R_2 = toeplitz( R_x_sort(dim: -1: 1), R_x_sort(dim: 1: end) );
                R_vir( dim*(qq - 1) + 1: dim*qq, dim*(pp - 1) + 1: dim*pp ) = R_2;
            end
        end
        %%  esprit for beta
        [U5 V5] = eigenshuffle(R_vir);
        UU5 = U5(1: dim, 1: signal_N);
        UU5_1 = U5(dim + 1: end, 1: signal_N);
        
%         [U6 V6 D6] = svd(R_y);
%         UU6 = U6(1: dim - 1, 1: signal_N);
%         UU6_1 = U6(2: end, 1: signal_N);
        
        R_phi_2 = inv(UU5'*UU5)*UU5'*UU5_1;
%         RR = sqrtm(R_phi_2*R_phi_2');
        [U3 V3] = eigenshuffle(R_phi_2); %eigenshuffle
        beta_esti =  ( -( angle( V3.' ))/pi );
%         beta_esti =  acosd( -( angle( V3.' ))/pi );
        %% estimation for alpha and polar
        s_vec_esti = UU5*U3;   % 精估计
        for ii = 1: signal_N
%             alpha_esti(ii) = asind( sum( angle(s_vec_esti(1: 1, ii)./s_vec_esti(2: 2, ii)) )/pi  );
            alpha_esti_1(ii) = ( sum( angle(s_vec_esti(1: dim - 1, ii)./s_vec_esti(2: dim, ii)) )/pi/(dim - 1)  );
            azi_esti_1(ii) = atand(alpha_esti_1(ii)/beta_esti(ii));
            pit_esti_1(ii) = asind( sqrt(alpha_esti_1(ii)^2 + beta_esti(ii)^2) );
        end
        [azi_esti_temp_1 Sort_1] = sort(azi_esti_1);
        azi_esti_in_1(kk, :) = azi_esti_temp_1;
        pit_esti_in_1(kk, :) = pit_esti_1(Sort_1);

        waitbar(kk/circle, h)
    end
    azi_error_1(jj) = sqrt( sum( sum( (azi_esti_in_1 - repmat(azi_ang, circle, 1)).^2 ) )/signal_N/circle );
    pit_error_1(jj) = sqrt( sum( sum( (pit_esti_in_1 - repmat(pit_ang, circle, 1)).^2 ) )/signal_N/circle );
    DOA_error_1(jj) = sqrt( (sum( sum( (azi_esti_in_1 - repmat(azi_ang, circle, 1)).^2 ) ) +...
        sum( sum( (pit_esti_in_1 - repmat(pit_ang, circle, 1)).^2 ) ))/signal_N/circle/2 );
    close(h)
end

%% figure
figure
semilogy(SNR, azi_error_1, 'b-s', 'linewidth', 1.2)
hold on
grid on
semilogy(SNR, pit_error_1, 'r-+', 'linewidth', 1.2)
hold on
semilogy(SNR, DOA_error_1, 'g-*', 'linewidth', 3)
legend('azi', 'pit', 'DOA')
toc