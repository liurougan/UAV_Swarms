function main_uav_swarm()
% UAV-swarm quantized-event distributed estimation (OCAM version, stabilized)
% 三步小改已集成：
%  1) 暖启动 M 步强制上报，抑制初期尖峰；
%  2) 基于创新协方差的自适应量化步长 Delta_i；
%  3) 更保守的初值 P0 与量测噪声 R 设置。
%
% 依赖：无统计工具箱、无映射工具箱（已内置 wrapToPiLocal / deg2radLocal）。
% 输出：控制台统计信息 + rmse_curve.png

rng(1);

% -------------------- Config --------------------
N       = 8;         % # of UAVs (sensors)
T       = 600;       % time steps
dt      = 0.1;

% === 改动 #3：更保守的初值与量测噪声 ===
P0      = 10*eye(4);                             % 初值更保守
R       = diag([3.0^2, (deg2radLocal(2.0))^2]);  % 距离[m]、方位[rad] 噪声

Q       = diag([0.02 0.2 0.02 0.2]);            % 过程噪声（CV）
x0      = [0;1; 0;0.5];

% 舰队轨迹参数
Rring   = 60;         % 环半径（必要时可调大以改善几何）
w       = 0.02;       % 角速度
phi     = linspace(0,2*pi,N+1); phi(end)=[];
uavPos  = @(k) [Rring*cos(w*k*dt+phi); Rring*sin(w*k*dt+phi)]; % 2 x N

% 事件触发与量化
alpha   = 0.05;       % NIS 检验显著性水平 => 1-alpha 置信
theta   = chi2_threshold(2, 1 - alpha);  % 2维创新
L       = 5;          % (2L+1) 级量化
DeltaBaseScale = 0.8; % 自适应步长系数，越小越细

% 通信与鲁棒项
rho     = 0.9;        % 链路成功率
g_sigma = 0.03;       % 随机增益扰动强度
use_CI  = true;

% === 改动 #1：暖启动 M 步强制上报 ===
M       = 30;

% -------------------- Init --------------------
[A,f] = f_cv(dt);
x     = x0;                            % 真值
xhat  = repmat(x0,1,N) + 0.5*randn(4,N);
P     = repmat(P0,1,1,N);

bits_sent = 0;
fires     = 0;
rmse      = zeros(T,1);

% 预先计算噪声的 Cholesky
cholQ = chol(Q,'lower');
cholR = chol(R,'lower');

% -------------------- Loop --------------------
for k = 1:T
    % 1) 真值推进
    x = f(x) + cholQ*randn(4,1);

    % 2) 无人机位置
    pos = uavPos(k);  % [2 x N]

    % 3) 预测
    for i=1:N
        [xhat(:,i), P(:,:,i)] = ekf_predict(xhat(:,i), P(:,:,i), A, Q);
    end

    % 4) 本地测量、触发、量化与广播
    inbox = cell(1,N);  % inbox{j}{p} = struct('H',H,'eps_tilde',eps_tilde)
    for i=1:N
        % 生成量测（相对距/角）
        [yi, hfun, H] = meas_rb(x, xhat(:,i), pos(:,i));
        yi = yi + cholR*randn(2,1);

        % 创新与 NIS
        ypred = hfun(xhat(:,i));
        eps_i = yi - ypred;
        eps_i(2) = wrapToPiLocal(eps_i(2));
        S_i   = H * P(:,:,i) * H' + R;
        nis   = eps_i' * (S_i \ eps_i);

        % === 改动 #1：暖启动 + 原触发 ===
        send_now = (k <= M) || (nis > theta);

        if send_now
            fires = fires + 1;

            % === 改动 #2：自适应量化步长（按创新尺度） ===
            % 对每个分量使用分量步长：Delta_i = c * sqrt(var)
            Delta_i = DeltaBaseScale * sqrt(max(diag(S_i), 1e-12));
            eps_tilde = midtread_quant(eps_i, Delta_i, L);

            bits_sent = bits_sent + numel(eps_i) * ceil(log2(2*L+1));

            % 本地量化感知更新（近似：附加量化噪声；可换为闭式 xi/Ξ）
            [xhat(:,i), P(:,:,i)] = mlq_update_approx(xhat(:,i), P(:,:,i), H, R, eps_tilde, g_sigma);

            % 广播到邻居（考虑丢包）
            for j=1:N
                if j==i, continue; end
                if rand < rho
                    inbox{j}{end+1} = struct('H',H,'eps_tilde',eps_tilde);
                end
            end
        end
    end

    % 5) 接收并顺序融合（量化更新）
    for j=1:N
        if isempty(inbox{j}), continue; end
        for p=1:numel(inbox{j})
            H        = inbox{j}{p}.H;
            eps_tild = inbox{j}{p}.eps_tilde;
            [xhat(:,j), P(:,:,j)] = mlq_update_approx(xhat(:,j), P(:,:,j), H, R, eps_tild, g_sigma);
        end
    end

    % 6) 邻居后验 CI 融合（环形拓扑：左右各一）
    if use_CI
        for j=1:N
            neis = unique([mod(j,N)+1, mod(j-2,N)+1]); % 两个邻居
            for ni = neis
                [xhat(:,j), P(:,:,j)] = ci_fuse(xhat(:,j), P(:,:,j), xhat(:,ni), P(:,:,ni));
            end
        end
    end

    % 7) 统计
    err = xhat - x;
    rmse(k) = sqrt(mean(sum(reshape(err([1,3],:),2,[]).^2,1)));
end

fprintf('Firing rate: %.2f%% | Avg bits/step: %.1f | Final RMSE: %.2f m\n', ...
    100*fires/(T*N), bits_sent/T, rmse(end));

% 画图并保存
figure('Color','w'); plot(rmse,'LineWidth',1.5); grid on;
xlabel('k'); ylabel('RMSE over agents (m)');
title('UAV-swarm distributed estimation: RMSE');
try
    exportgraphics(gcf,'rmse_curve.png');  % R2020a+
catch
    saveas(gcf,'rmse_curve.png');
end

% ==================== Helper functions ====================

function [A,f] = f_cv(dt)
    A = [1 dt 0  0;
         0  1 0  0;
         0  0 1 dt;
         0  0 0  1];
    f = @(x) A*x;
end

function [x_,P_] = ekf_predict(x,P,A,Q)
    x_ = A*x; 
    P_ = A*P*A' + Q;
end

function [yi,h,H] = meas_rb(xtrue, xpred, sensorPos)
    % 量测模型（相对距/角），同时线性化矩阵 H 在 xpred 处
    px = xtrue(1); py = xtrue(3);
    dx = px - sensorPos(1); dy = py - sensorPos(2);
    r  = sqrt(dx^2 + dy^2);
    b  = atan2(dy,dx);
    yi = [r; b];    % 噪声在主循环处加入

    % 线性化
    pxp = xpred(1); pyp = xpred(3);
    dxp = pxp - sensorPos(1); dyp = pyp - sensorPos(2);
    rp  = sqrt(dxp^2 + dyp^2) + 1e-9;

    h = @(x)[ sqrt((x(1)-sensorPos(1))^2 + (x(3)-sensorPos(2))^2);
              atan2(x(3)-sensorPos(2), x(1)-sensorPos(1)) ];

    H = zeros(2,4);
    H(1,1) = dxp/rp;        H(1,3) = dyp/rp;
    H(2,1) = -dyp/(rp^2);   H(2,3) =  dxp/(rp^2);
end

function eps_t = midtread_quant(eps, Delta, L)
    % 支持标量或分量步长 Delta（长度与 eps 相同）
    if isscalar(Delta)
        D = [Delta; Delta];
    else
        D = Delta(:); 
        if numel(D) ~= numel(eps), D = repmat(D(1), numel(eps), 1); end
    end
    sat = L.*D;
    q   = D .* round(eps ./ D);
    q   = max(min(q, sat), -sat);
    q(2) = wrapToPiLocal(q(2));
    eps_t = q;
end

function [x,P] = mlq_update_approx(x,P,H,R,eps_tilde,g_sigma)
    % 量化感知的近似更新：把量化误差近似为附加噪声 (Delta^2/12)
    % 这里无法直接得知 Delta，故用 eps_tilde 的分量尺度保守近似
    Delta_est = max(abs(eps_tilde), 1e-3);
    SigmaQ_add = diag((Delta_est.^2)/12);

    S = H*P*H' + R + SigmaQ_add;
    K = (P*H') / S;

    % 鲁棒增益扰动
    G = g_sigma * randn(size(K));
    Kt = K + G;

    x  = x + Kt * eps_tilde;
    I  = eye(size(P));
    P  = (I - Kt*H)*P*(I - Kt*H)' + Kt*(R+SigmaQ_add)*Kt'; % Joseph 形式
end

function [xf,Pf] = ci_fuse(x1,P1,x2,P2)
    % 两源 CI：线扫 omega ∈ [0,1]
    invP1 = inv(P1); invP2 = inv(P2);
    best = inf; wbest = 0.5;
    for w = 0:0.05:1
        Pinv = w*invP1 + (1-w)*invP2;
        J = -log(det(Pinv) + 1e-12);
        if J < best, best = J; wbest = w; end
    end
    Pinv = wbest*invP1 + (1-wbest)*invP2;
    Pf   = inv(Pinv);
    xf   = Pf*(wbest*invP1*x1 + (1-wbest)*invP2*x2);
end

function th = chi2_threshold(m, p)
    % 简易卡方反函数（无统计工具箱时）
    f = @(t) gammainc(max(t,0)/2, m/2) - p;
    guess = max(m + sqrt(2*m)*erfinv(2*p-1)*sqrt(2), 1e-6);
    th = fzero(f, guess);
    if ~isfinite(th) || th<=0
        if m==2 && abs(p-0.95)<1e-3, th = 5.9915; else, th = m; end
    end
end

function a = wrapToPiLocal(a)
    a = mod(a + pi, 2*pi) - pi;
end

function r = deg2radLocal(d)
    r = (pi/180) * d;
end

end
