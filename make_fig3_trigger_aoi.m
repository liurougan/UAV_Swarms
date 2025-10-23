function make_fig3_trigger_aoi_combined_fixAoI()
% Fig.3 — Trigger rate & AoI (publication-ready, fixed AoI definition)
% 生成：
%   fig3a_trigger_hist.*        (单图)
%   fig3b_aoi_hist.*            (单图)
%   fig3_trigger_aoi_combined.* (合并面板，AoI含均值/95%线)
rng(1);

%% ---------- Baseline (与 Fig.1/2 对齐) ----------
N  = 8;   T = 600;   dt = 0.1;
[A,f] = f_cv(dt);
Q  = diag([0.02 0.2 0.02 0.2]);
R  = diag([3.0^2, (deg2radLocal(2.0))^2]);
x0 = [0;1; 0;0.5];    P0 = 10*eye(4);

Rring = 100;  w = 0.02;
phi    = linspace(0,2*pi,N+1); phi(end)=[];
uavPos = @(k) [Rring*cos(w*k*dt+phi); Rring*sin(w*k*dt+phi)]; % 2xN

alpha   = 0.15;  theta = chi2_threshold(2, 1-alpha);
rho     = 0.9;   g_sigma = 0.005;
M       = 80;    use_CI  = true;   kNN = 3;

% 量化（与 Fig.1 基线一致）
L_baseline = 9;        DeltaBaseScale = 0.25;

% 样式
fontName='Times New Roman'; fs_ax=11; fs_lbl=12; fs_leg=10;

% 预生成真值与位置
cholQ = chol(Q,'lower');  cholR = chol(R,'lower');
x_true = zeros(4,T); x_true(:,1)=x0;
for k=2:T, x_true(:,k)=f(x_true(:,k-1))+cholQ*randn(4,1); end
pos_all = zeros(2,N,T); for k=1:T, pos_all(:,:,k)=uavPos(k); end

%% ---------- 两种方法：事件(不量化) & 量化事件 ----------
R_e = run_method(false, L_baseline, DeltaBaseScale);              % 事件-不量化
R_q = run_method(true,  L_baseline, DeltaBaseScale);              % 量化事件

% 控制台指标（用于 caption/table）
prc = @(v,p) prctile(v,p);
fprintf('\n==== Fig.3 Metrics (over %d steps, %d agents) ====\n', T, N);
fprintf('[Event-noQuant] firing = %.2f%% | bits/step ≈ %.1f | AoI mean = %.2f, p95 = %.2f\n', ...
        100*sum(R_e.triggers_per_step)/(T*N), R_e.bits_sent/T, mean(R_e.aoi_all), prc(R_e.aoi_all,95));
fprintf('[Quantized   ] firing = %.2f%% | bits/step ≈ %.1f | AoI mean = %.2f, p95 = %.2f\n\n', ...
        100*sum(R_q.triggers_per_step)/(T*N), R_q.bits_sent/T, mean(R_q.aoi_all), prc(R_q.aoi_all,95));

%% ---------- Fig.3a：每步触发数分布 ----------
edges = -0.5:1:(N+0.5);               % 0..N 的整数箱
ct_e  = histcounts(R_e.triggers_per_step, edges);
ct_q  = histcounts(R_q.triggers_per_step, edges);
pmf_e = ct_e / T;  pmf_q = ct_q / T;  xcat = 0:N;

figure('Color','w','Units','inches','Position',[0 0 6.0 3.8]);
b = bar(xcat, [pmf_e(:) pmf_q(:)], 'grouped'); grid on; box on;
b(1).FaceColor = [0.30 0.30 0.85];  b(2).FaceColor = [0.90 0.50 0.20];
set(gca,'FontName',fontName,'FontSize',fs_ax,'LineWidth',1);
xlabel('# events per step','FontName',fontName,'FontSize',fs_lbl);
ylabel('Proportion of steps','FontName',fontName,'FontSize',fs_lbl);
legend({'Event (no quant)','Quantized (ours)'},'Location','northeast','Box','on', ...
       'FontName',fontName,'FontSize',fs_leg);
xlim([-0.5 N+0.5]);
export_fig('fig3a_trigger_hist');

%% ---------- Fig.3b：AoI 分布（按“节点当前可用信息新鲜度”定义） ----------
% 为了观感，箱宽 1，最大边界取两法 99 分位的上界（封顶 25）
maxEdge = min(25, ceil(max([prc(R_e.aoi_all,99), prc(R_q.aoi_all,99)])+1));
if maxEdge < 5, maxEdge = 5; end                    % 防止范围过窄
edgesA = 0:1:maxEdge;

figure('Color','w','Units','inches','Position',[0 0 6.0 3.8]); hold on; box on; grid on;
histogram(R_e.aoi_all, edgesA, 'Normalization','probability', ...
          'FaceColor',[0.40 0.40 0.40], 'FaceAlpha',0.35, 'EdgeColor','none');
histogram(R_q.aoi_all, edgesA, 'Normalization','probability', ...
          'FaceColor',[0.10 0.45 0.85], 'FaceAlpha',0.35, 'EdgeColor','none');
set(gca,'FontName',fontName,'FontSize',fs_ax,'LineWidth',1);
xlabel('AoI per agent at end of step (steps)','FontName',fontName,'FontSize',fs_lbl);
ylabel('Probability','FontName',fontName,'FontSize',fs_lbl);
legend({'Event (no quant)','Quantized (ours)'},'Location','northeast','Box','on', ...
       'FontName',fontName,'FontSize',fs_leg);
xlim([0 maxEdge]);
export_fig('fig3b_aoi_hist');

%% ---------- 合并面板：Fig.3(a)(b) + 均值/95% 竖线 ----------
mu_e  = mean(R_e.aoi_all);  p95_e = prc(R_e.aoi_all,95);
mu_q  = mean(R_q.aoi_all);  p95_q = prc(R_q.aoi_all,95);

figure('Color','w','Units','inches','Position',[0 0 7.0 3.6]);
tiledlayout(1,2,'Padding','compact','TileSpacing','compact');

% (a) 触发分布
nexttile;
b = bar(xcat, [pmf_e(:) pmf_q(:)], 'grouped'); grid on; box on;
b(1).FaceColor = [0.30 0.30 0.85];  b(2).FaceColor = [0.90 0.50 0.20];
set(gca,'FontName',fontName,'FontSize',fs_ax,'LineWidth',1);
xlabel('# events per step','FontName',fontName,'FontSize',fs_lbl);
ylabel('Proportion of steps','FontName',fontName,'FontSize',fs_lbl);
xlim([-0.5 N+0.5]);
legend({'Event (no quant)','Quantized (ours)'}, ...
    'Location','northeast','Box','on','FontName',fontName,'FontSize',fs_leg);
text(0.02,0.95,'(a)','Units','normalized','FontName',fontName,'FontSize',fs_lbl);

% (b) AoI 直方 + 均值/95% 线
nexttile; hold on; box on; grid on;
histogram(R_e.aoi_all, edgesA, 'Normalization','probability', ...
          'FaceColor',[0.40 0.40 0.40], 'FaceAlpha',0.35, 'EdgeColor','none');
histogram(R_q.aoi_all, edgesA, 'Normalization','probability', ...
          'FaceColor',[0.10 0.45 0.85], 'FaceAlpha',0.35, 'EdgeColor','none');
xline(mu_e,  '-','Color',[.4 .4 .4],'LineWidth',1.2);
xline(p95_e, '--','Color',[.4 .4 .4],'LineWidth',1.2);
xline(mu_q,  '-','Color',[0.10 0.45 0.85],'LineWidth',1.2);
xline(p95_q, '--','Color',[0.10 0.45 0.85],'LineWidth',1.2);
set(gca,'FontName',fontName,'FontSize',fs_ax,'LineWidth',1);
xlabel('AoI per agent at end of step (steps)','FontName',fontName,'FontSize',fs_lbl);
ylabel('Probability','FontName',fontName,'FontSize',fs_lbl);
xlim([0 maxEdge]);
legend({'Event (no quant)','Quantized (ours)', ...
        'mean (Event)','p95 (Event)','mean (Quant)','p95 (Quant)'}, ...
    'Location','northeast','Box','on','FontName',fontName,'FontSize',fs_leg);
text(0.02,0.95,'(b)','Units','normalized','FontName',fontName,'FontSize',fs_lbl);

export_fig('fig3_trigger_aoi_combined');

disp('Saved: fig3a_trigger_hist.*, fig3b_aoi_hist.*, fig3_trigger_aoi_combined.*');

%% ================== 嵌套：方法仿真（含 AoI 轨迹） ==================
    function Rm = run_method(use_quant, Lopt, DeltaCoeff)
        xhat = repmat(x0,1,N) + 0.5*randn(4,N);
        Pcov = repmat(P0,1,1,N);
        triggers_per_step = zeros(T,1);
        bits_sent = 0;

        % —— AoI: “每个接收节点当前可用信息的新鲜度” —— %
        % AoI_j(k): 第 j 个节点在步 k 结束时距“最近一次成功接收外部消息”的步数
        AoI = zeros(N,1);          % 初始为 0（假设一开始是“新鲜”的）
        aoi_all = [];              % 收集所有节点各步 AoI，用于直方图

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
                yi = yi + cholR*randn(2,1);
                ypred = hfun(xhat(:,i));
                eps_i = yi - ypred; eps_i(2) = wrapToPiLocal(eps_i(2));
                S_i = H*Pcov(:,:,i)*H' + R;
                nis = eps_i' * (S_i \ eps_i);

                send_now = (k<=M) || (nis > theta);
                if send_now
                    triggers_per_step(k) = triggers_per_step(k) + 1;

                    if use_quant
                        if k<=M
                            eps_t = eps_i; Dv=[0;0]; bits_sent = bits_sent + 2*32;
                        else
                            Dv    = DeltaCoeff * sqrt(max(diag(S_i),1e-12));
                            eps_t = midtread_quant(eps_i, Dv, Lopt);
                            bits_sent = bits_sent + 2*ceil(log2(2*Lopt+1));
                        end
                    else
                        eps_t = eps_i; Dv=[0;0]; bits_sent = bits_sent + 2*32;
                    end

                    [xhat(:,i), Pcov(:,:,i)] = mlq_update_approx( ...
                        xhat(:,i), Pcov(:,:,i), H, R, eps_t, g_sigma, Dv);

                    % 广播（有丢包），携带 sent_time=k
                    for j=1:N
                        if j==i, continue; end
                        if rand < rho
                            inbox{j}{end+1} = struct('H',H,'eps',eps_t,'Delta',Dv,'sent_time',k);
                        end
                    end
                end
            end

            % 默认每步 AoI +1（如果收到了消息会覆盖成更小的值）
            AoI = AoI + 1;

            % 接收并更新；把 AoI_j 置为本步收到的消息中“最小 age”
            for j=1:N
                pkts = inbox{j};
                if isempty(pkts), continue; end
                min_age = inf;
                for p=1:numel(pkts)
                    H = pkts{p}.H; ep = pkts{p}.eps; Dv = pkts{p}.Delta;
                    [xhat(:,j), Pcov(:,:,j)] = mlq_update_approx( ...
                        xhat(:,j), Pcov(:,:,j), H, R, ep, g_sigma, Dv);
                    min_age = min(min_age, k - pkts{p}.sent_time);
                end
                if isfinite(min_age)
                    AoI(j) = min(AoI(j), min_age); % 用最新收到的信息刷新 AoI
                end
            end

            % 共识融合（不影响 AoI 的定义）
            if use_CI
                for j=1:N
                    idx = unique(mod((j-1)+(-kNN:kNN),N)+1); idx(idx==j)=[];
                    for ni = idx
                        [xhat(:,j), Pcov(:,:,j)] = ci_fuse(xhat(:,j), Pcov(:,:,j), xhat(:,ni), Pcov(:,:,ni));
                    end
                end
            end

            % 记录 AoI（所有节点）
            aoi_all = [aoi_all; AoI(:)]; %#ok<AGROW>
        end

        Rm.triggers_per_step = triggers_per_step;
        Rm.aoi_all = aoi_all;           % 用于直方图
        Rm.bits_sent = bits_sent;
    end
end

%% ================== Helpers ==================
function [A,f] = f_cv(dt)
A=[1 dt 0 0; 0 1 0 0; 0 0 1 dt; 0 0 0 1]; f=@(x)A*x;
end
function [yi,h,H] = meas_rb(xtrue, xpred, sensorPos)
dx=xtrue(1)-sensorPos(1); dy=xtrue(3)-sensorPos(2);
r=sqrt(dx^2+dy^2); b=atan2(dy,dx); yi=[r;b];
dxp=xpred(1)-sensorPos(1); dyp=xpred(3)-sensorPos(2); rp=sqrt(dxp^2+dyp^2)+1e-9;
h=@(x)[ sqrt((x(1)-sensorPos(1))^2 + (x(3)-sensorPos(2))^2);
        atan2(x(3)-sensorPos(2), x(1)-sensorPos(1)) ];
H=zeros(2,4);
H(1,1)=dxp/rp;      H(1,3)=dyp/rp;
H(2,1)=-dyp/(rp^2); H(2,3)= dxp/(rp^2);
end
function eps_t = midtread_quant(eps, Delta_vec, L)
if isscalar(Delta_vec), Delta_vec=[Delta_vec;Delta_vec]; end
D=Delta_vec(:); sat=L.*D; q=D.*round(eps./D);
q=max(min(q,sat),-sat); q(2)=wrapToPiLocal(q(2)); eps_t=q;
end
function [x,P] = mlq_update_approx(x,P,H,R,eps_tilde,g_sigma,Delta_vec)
if nargin<7, Delta_vec=[0;0]; end
if isscalar(Delta_vec), Delta_vec=[Delta_vec;Delta_vec]; end
SigmaQ_add=diag((Delta_vec(:).^2)/12);
S=H*P*H'+R+SigmaQ_add; K=(P*H')/S; G=g_sigma*randn(size(K)); Kt=K+G;
x=x+Kt*eps_tilde; I=eye(size(P));
P=(I-Kt*H)*P*(I-Kt*H)'+Kt*(R+SigmaQ_add)*Kt';
end
function [xf,Pf] = ci_fuse(x1,P1,x2,P2)
invP1=inv(P1); invP2=inv(P2); best=inf; wbest=0.5;
for w=0:0.01:1
    Pinv=w*invP1+(1-w)*invP2; J=-log(det(Pinv)+1e-12);
    if J<best, best=J; wbest=w; end
end
Pinv=wbest*invP1+(1-wbest)*invP2; Pf=inv(Pinv);
xf=Pf*(wbest*invP1*x1+(1-wbest)*invP2*x2);
end
function th = chi2_threshold(m,p)
f=@(t)gammainc(max(t,0)/2,m/2)-p;
guess=max(m+sqrt(2*m)*erfinv(2*p-1)*sqrt(2),1e-6);
th=fzero(f,guess);
if ~isfinite(th)||th<=0, if m==2&&abs(p-0.95)<1e-3, th=5.9915; else, th=m; end, end
end
function a = wrapToPiLocal(a), a = mod(a + pi, 2*pi) - pi; end
function r = deg2radLocal(d), r=(pi/180)*d; end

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
