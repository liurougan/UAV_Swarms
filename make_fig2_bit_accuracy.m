function make_fig2_bit_accuracy()
% Fig.2 — Bit–Accuracy curve (x: avg bits/step, y: tail RMSE)
% Sweep L in {3,5,7} and DeltaBaseScale in {0.4,0.6,0.8,1.0,1.2}
rng(1);

% ========= Baseline scenario (与Fig.1一致，便于可比) =========
N  = 8;   T = 600;   dt = 0.1;
[A,f] = f_cv(dt);
Q  = diag([0.02 0.2 0.02 0.2]);
R  = diag([3.0^2, (deg2radLocal(2.0))^2]);
x0 = [0;1; 0;0.5];
P0 = 10*eye(4);

Rring = 100;  w = 0.02;
phi    = linspace(0,2*pi,N+1); phi(end)=[];
uavPos = @(k) [Rring*cos(w*k*dt+phi); Rring*sin(w*k*dt+phi)]; % 2xN

alpha   = 0.15;                    % 触发阈值（NIS 置信 85%）
theta   = chi2_threshold(2, 1-alpha);
rho     = 0.9;                     % 链路成功率
g_sigma = 0.005;                   % 增益扰动（稳健项）
M       = 80;                      % 暖启动（不量化）
use_CI  = true;                    % 开启 CI
kNN     = 3;                       % CI 邻居 ±1, ±2, ±3
smoDisp = 7;                       % 仅用于展示时的平滑（本图不需要）

Ls = [3 5 7];
Ds = [0.4 0.6 0.8 1.0 1.2];

% 预生成真值与传感器位置（所有 sweep 共享，公平比较）
cholQ = chol(Q,'lower');  cholR = chol(R,'lower');
x_true = zeros(4,T); x_true(:,1) = x0;
for k=2:T, x_true(:,k) = f(x_true(:,k-1)) + cholQ*randn(4,1); end
pos_all = zeros(2,N,T); for k=1:T, pos_all(:,:,k)=uavPos(k); end

% ========= 扫描并记录 (只跑“量化事件”方法) =========
rows = numel(Ls)*numel(Ds);
Bits  = zeros(rows,1);
RMSE  = zeros(rows,1);
L_col = zeros(rows,1);
D_col = zeros(rows,1);
r = 1;

for ii = 1:numel(Ls)
    L = Ls(ii);
    for jj = 1:numel(Ds)
        DeltaScale = Ds(jj);

        % —— 单次仿真：量化事件（其余参数与Fig.1一致）——
        [bits_per_step, tail_rmse] = run_quantized_once(...
            L, DeltaScale, ...
            A, Q, R, x0, P0, ...
            x_true, pos_all, ...
            theta, rho, g_sigma, M, use_CI, kNN);

        Bits(r)  = bits_per_step;
        RMSE(r)  = tail_rmse;
        L_col(r) = L;
        D_col(r) = DeltaScale;
        r = r + 1;
    end
end

% ========= 画 Bit–Accuracy 曲线（单图例：颜色=L，marker=Δ） =========
fontName = 'Times New Roman'; fs_ax=11; fs_lbl=12; fs_leg=10;
markers = {'o','s','^','d','v'};             % Δ: 0.4,0.6,0.8,1.0,1.2
colors  = lines(numel(Ls));                   % L: 3,5,7

% 先按 L 聚类并按 Δ 从小到大排序
figure('Color','w','Units','inches','Position',[0 0 6.0 4.0]); hold on; grid on; box on;
hL = gobjects(numel(Ls),1);
for ii = 1:numel(Ls)
    idx  = (L_col==Ls(ii));
    bits = Bits(idx); rmse = RMSE(idx); dval = D_col(idx);
    [dval, order] = sort(dval); bits = bits(order); rmse = rmse(order);

    hL(ii) = plot(bits, rmse, '-', 'LineWidth', 2, 'Color', colors(ii,:)); % 线表示 L
    % 逐点 marker 表示 Δ
    for jj = 1:numel(dval)
        plot(bits(jj), rmse(jj), markers{jj}, ...
            'MarkerSize', 6, 'LineWidth', 1.2, ...
            'Color', colors(ii,:), 'MarkerFaceColor','w');
    end
end

% 轴样式与范围（更稳更干净）
set(gca,'FontName',fontName,'FontSize',fs_ax,'LineWidth',1);
xlabel('Average bits per step','FontName',fontName,'FontSize',fs_lbl);
ylabel('Tail RMSE (m)','FontName',fontName,'FontSize',fs_lbl);
xlim([min(Bits)*0.95, max(Bits)*1.05]);
ymax = ceil((max(RMSE)*1.05)/0.1)*0.1; ylim([0, ymax]);

% 单图例：只标注 L
legend(hL, compose('L = %d', Ls), 'Location','northeast', ...
       'Box','on','FontName',fontName,'FontSize',fs_leg);

% 导出彩色稿
export_fig('fig2_bit_accuracy');

% （可选）黑白打印版：线型区分 L，marker 仍区分 Δ
figure('Color','w','Units','inches','Position',[0 0 6.0 4.0]); hold on; grid on; box on;
styles = {'-','--',':'};                     % L=3,5,7 的线型
for ii = 1:numel(Ls)
    idx  = (L_col==Ls(ii));
    bits = Bits(idx); rmse = RMSE(idx); dval = D_col(idx);
    [dval, order] = sort(dval); bits = bits(order); rmse = rmse(order);

    plot(bits, rmse, styles{ii}, 'Color','k', 'LineWidth', 2);
    for jj=1:numel(dval)
        plot(bits(jj), rmse(jj), markers{jj}, ...
            'MarkerSize', 6, 'LineWidth', 1.2, 'Color','k', 'MarkerFaceColor','w');
    end
end
set(gca,'FontName',fontName,'FontSize',fs_ax,'LineWidth',1);
xlabel('Average bits per step','FontName',fontName,'FontSize',fs_lbl);
ylabel('Tail RMSE (m)','FontName',fontName,'FontSize',fs_lbl);
xlim([min(Bits)*0.95, max(Bits)*1.05]); ylim([0, ymax]);
legend(compose('L = %d', Ls), 'Location','northeast','Box','on', ...
       'FontName',fontName,'FontSize',fs_leg);

xpad = 0.04*(max(Bits)-min(Bits));
xlim([min(Bits)-xpad, max(Bits)+xpad]);

ymax = ceil(max(RMSE)*1.15*10)/10;   % 取到小数一位的上包络
ylim([0, ymax]);
if ymax <= 2.5
    set(gca,'YTick',0:0.2:ymax);    % 细刻度更易读
else
    set(gca,'YTick',0:0.5:ymax);    % 范围更大时用 0.5 步进
end



export_fig('fig2_bit_accuracy_bw');


%% =============== 内部函数：单次量化事件仿真 =================
    function [bits_per_step, tail_rmse] = run_quantized_once(Lloc, DeltaScale, ...
            A,Q,R,x0,P0, x_true, pos_all, theta, rho, g_sigma, M, use_CI, kNN)

        N = size(pos_all,2); T = size(pos_all,3);
        xhat = repmat(x0,1,N) + 0.5*randn(4,N);
        Pcov = repmat(P0,1,1,N);
        rmse = zeros(T,1);
        bits_sent = 0;

        for k=1:T
            % 预测
            for i=1:N
                xhat(:,i) = A*xhat(:,i);
                Pcov(:,:,i) = A*Pcov(:,:,i)*A' + Q;
            end

            % 本地量测/触发/更新/广播
            inbox = cell(1,N);
            for i=1:N
                [yi, hfun, H] = meas_rb(x_true(:,k), xhat(:,i), pos_all(:,i,k));
                yi = yi + chol(chol(R),'lower')*randn(2,1); % 注意：这里用 R 的 chol 更稳
                ypred = hfun(xhat(:,i));
                eps_i = yi - ypred;  eps_i(2) = wrapToPiLocal(eps_i(2));
                S_i = H*Pcov(:,:,i)*H' + R;
                nis = eps_i' * (S_i \ eps_i);

                send_now = (k<=M) || (nis > theta);
                if send_now
                    if k<=M
                        eps_t = eps_i; Dv=[0;0]; bits_sent = bits_sent + 2*32;
                    else
                        Dv = DeltaScale * sqrt(max(diag(S_i),1e-12));
                        eps_t = midtread_quant(eps_i, Dv, Lloc);
                        bits_sent = bits_sent + 2*ceil(log2(2*Lloc+1));
                    end
                    [xhat(:,i), Pcov(:,:,i)] = mlq_update_approx( ...
                        xhat(:,i), Pcov(:,:,i), H, R, eps_t, g_sigma, Dv);

                    % 广播（可能丢包）
                    for j=1:N
                        if j==i, continue; end
                        if rand < rho
                            inbox{j}{end+1} = struct('H',H,'eps',eps_t,'Delta',Dv);
                        end
                    end
                end
            end

            % 接收并更新
            for j=1:N
                pkts = inbox{j};
                if isempty(pkts), continue; end
                for p=1:numel(pkts)
                    H  = pkts{p}.H;
                    ep = pkts{p}.eps;
                    Dv = pkts{p}.Delta;
                    [xhat(:,j), Pcov(:,:,j)] = mlq_update_approx( ...
                        xhat(:,j), Pcov(:,:,j), H, R, ep, g_sigma, Dv);
                end
            end

            % CI 融合
            if use_CI
                for j=1:N
                    idx = unique(mod((j-1)+(-kNN:kNN), N)+1); idx(idx==j)=[];
                    for ni = idx
                        [xhat(:,j), Pcov(:,:,j)] = ci_fuse(xhat(:,j), Pcov(:,:,j), xhat(:,ni), Pcov(:,:,ni));
                    end
                end
            end

            % 记录 RMSE
            e = xhat - x_true(:,k);
            rmse(k) = sqrt(mean(sum(reshape(e([1,3],:),2,[]).^2,1)));
        end

        % 指标
        bits_per_step = bits_sent / T;
        tail = (T-99):T;
        tail_rmse = mean(rmse(tail));
    end
end

%% ====================== 工具函数（与Fig.1一致） ======================
function [A,f] = f_cv(dt)
A=[1 dt 0 0; 0 1 0 0; 0 0 1 dt; 0 0 0 1]; f=@(x)A*x;
end

function [yi,h,H] = meas_rb(xtrue, xpred, sensorPos)
dx = xtrue(1) - sensorPos(1);  dy = xtrue(3) - sensorPos(2);
r  = sqrt(dx^2 + dy^2);        b  = atan2(dy,dx);
yi = [r; b];

dxp = xpred(1) - sensorPos(1); dyp = xpred(3) - sensorPos(2);
rp  = sqrt(dxp^2 + dyp^2) + 1e-9;
h   = @(x)[ sqrt((x(1)-sensorPos(1))^2 + (x(3)-sensorPos(2))^2);
            atan2(x(3)-sensorPos(2), x(1)-sensorPos(1)) ];
H   = zeros(2,4);
H(1,1)=dxp/rp;      H(1,3)=dyp/rp;
H(2,1)=-dyp/(rp^2); H(2,3)= dxp/(rp^2);
end

function eps_t = midtread_quant(eps, Delta_vec, L)
if isscalar(Delta_vec), Delta_vec=[Delta_vec; Delta_vec]; end
D = Delta_vec(:);  sat = L.*D;
q = D .* round(eps ./ D);
q = max(min(q, sat), -sat);
q(2) = wrapToPiLocal(q(2));
eps_t = q;
end

function [x,P] = mlq_update_approx(x,P,H,R,eps_tilde,g_sigma,Delta_vec)
if nargin<7, Delta_vec=[0;0]; end
if isscalar(Delta_vec), Delta_vec=[Delta_vec;Delta_vec]; end
SigmaQ_add = diag((Delta_vec(:).^2)/12);   % 量化噪声建模
S  = H*P*H' + R + SigmaQ_add;
K  = (P*H')/S;
G  = g_sigma * randn(size(K));
Kt = K + G;
x  = x + Kt * eps_tilde;
I  = eye(size(P));
P  = (I - Kt*H)*P*(I - Kt*H)' + Kt*(R+SigmaQ_add)*Kt'; % Joseph form
end

function [xf,Pf] = ci_fuse(x1,P1,x2,P2)
invP1 = inv(P1); invP2 = inv(P2);
best = inf; wbest = 0.5;
for w=0:0.01:1
    Pinv = w*invP1 + (1-w)*invP2;
    J = -log(det(Pinv)+1e-12);
    if J<best, best=J; wbest=w; end
end
Pinv = wbest*invP1 + (1-wbest)*invP2;
Pf   = inv(Pinv);
xf   = Pf*(wbest*invP1*x1 + (1-wbest)*invP2*x2);
end

function th = chi2_threshold(m,p)
f = @(t) gammainc(max(t,0)/2, m/2) - p;
guess = max(m + sqrt(2*m)*erfinv(2*p-1)*sqrt(2), 1e-6);
th = fzero(f, guess);
if ~isfinite(th) || th<=0
    if m==2 && abs(p-0.95)<1e-3, th=5.9915; else, th=m; end
end
end

function a = wrapToPiLocal(a), a = mod(a + pi, 2*pi) - pi; end
function r = deg2radLocal(d), r = (pi/180)*d; end

function export_fig(basename)
try
    exportgraphics(gcf,[basename '.png'],'Resolution',600);
    exportgraphics(gcf,[basename '.pdf'],'ContentType','vector');
    exportgraphics(gcf,[basename '.eps'],'ContentType','vector');
catch
    saveas(gcf,[basename '.png']); 
    saveas(gcf,[basename '.pdf']);
    saveas(gcf,[basename '.eps'],'epsc');
end
end
