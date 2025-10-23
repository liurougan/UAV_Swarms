function make_fig6_rho_sweep_opt()
% Fig.6 — Packet success rate (rho) sweep (优化：图例轴外底部 + 非TeX标签)
% 面板 (a) RMSE vs. time (MC均值)  (b) Tail RMSE (mean±std, 左轴) + Avg. bits/step (右轴)
% 扫描 rho∈{0.60, 0.75, 0.90}; 使用 CRN，MC=24（可调）。导出单图与合并图。
rng(1);

%% ---------- Baseline (与前文一致) ----------
N  = 8;   T = 600;   dt = 0.1;
[A,f] = f_cv(dt);
Q  = diag([0.02 0.2 0.02 0.2]);
R  = diag([3.0^2, (deg2radLocal(2.0))^2]);
x0 = [0;1; 0;0.5];    P0 = 10*eye(4);

Rring = 100;  w = 0.02;
phi    = linspace(0,2*pi,N+1); phi(end)=[];
uavPos = @(k) [Rring*cos(w*k*dt+phi); Rring*sin(w*k*dt+phi)]; % 2xN

alpha   = 0.15;  theta = chi2_threshold(2, 1-alpha);
% rho 将被扫描
g_sigma = 0.005;       % 与主文一致
M       = 80;          % 暖启动
use_CI  = true;  kNN = 3;
L = 9;        DeltaBaseScale = 0.25;

% 扫描与 MC 设置
rhos = [0.60 0.75 0.90];
MC   = 24;

% 画图风格
fontName='Times New Roman'; fs_ax=11; fs_lbl=12; fs_leg=10; smo=7;
colors = [0.85 0.40 0.20; 0.30 0.60 0.30; 0.10 0.45 0.85]; % 对应三条曲线
legLabels = compose('rho=%.2f', rhos);  % 非TeX标签，避免渲染问题

%% ---------- CRN：预生成 MC 条轨迹（各 rho 共享） ----------
cholQ = chol(Q,'lower'); cholR = chol(R,'lower');
xTrueList = cell(MC,1); posList = cell(MC,1);
for m = 1:MC
    rng(3000 + m);                                % 轨迹种子
    x_true = zeros(4,T); x_true(:,1) = x0;
    for k=2:T, x_true(:,k) = f(x_true(:,k-1)) + cholQ*randn(4,1); end
    pos_all = zeros(2,N,T);
    for k=1:T, pos_all(:,:,k) = uavPos(k); end
    xTrueList{m} = x_true; posList{m} = pos_all;
end

%% ---------- Monte Carlo：对每个 rho 统计 ----------
tail_mean = zeros(size(rhos));
tail_std  = zeros(size(rhos));
bits_mean = zeros(size(rhos));
fire_mean = zeros(size(rhos));
rmse_mean_t = zeros(T, numel(rhos));  % (a) 面板用：每个时间步的MC均值

for ri = 1:numel(rhos)
    rho = rhos(ri);
    tails=[]; bits_acc=[]; fires_acc=[]; rmse_stack = zeros(T,MC);

    for m = 1:MC
        % —— CRN：固定每个trial的噪声/丢包序列（跨 rho 对齐）——
        rng(5000 + m);
        x_true  = xTrueList{m};
        pos_all = posList{m};

        [rmse, bits_sent, fires] = run_quantized_once( ...
            A,Q,R,x0,P0,x_true,pos_all, ...
            theta,rho,g_sigma,M,use_CI,kNN,L,DeltaBaseScale,cholR);

        tails(end+1)    = mean(rmse((T-99):T)); %#ok<AGROW>
        bits_acc(end+1) = bits_sent/T;         %#ok<AGROW>
        fires_acc(end+1)= 100*fires/(T*N);     %#ok<AGROW>
        rmse_stack(:,m) = rmse;
    end

    tail_mean(ri)=mean(tails);
    tail_std(ri) =std(tails);
    bits_mean(ri)=mean(bits_acc);
    fire_mean(ri)=mean(fires_acc);
    rmse_mean_t(:,ri) = mean(rmse_stack,2);
end

%% ---------- (a) RMSE vs. time（MC均值曲线；图例轴外底部） ----------
figA = figure('Color','w','Units','inches','Position',[0 0 6.0 4.2]); hold on; grid on; box on;
for ri=1:numel(rhos)
    plot(movmean(rmse_mean_t(:,ri),smo),'LineWidth',2,'Color',colors(ri,:));
end
set(gca,'FontName',fontName,'FontSize',fs_ax,'LineWidth',1, ...
        'XLim',[1 T], 'XTick',0:100:T);
xlabel('Time step, k','FontName',fontName,'FontSize',fs_lbl);
ylabel('RMSE over agents (m)','FontName',fontName,'FontSize',fs_lbl);

lg = legend(legLabels, 'Box','on','FontName',fontName,'FontSize',fs_leg, ...
    'Interpreter','none','Location','southeast','Orientation','horizontal');
set(gcf,'PaperPositionMode','auto');  % 防止导出裁剪
export_fig('fig6a_rmse_vs_time_rho'); clear lg

%% ---------- (b) Tail RMSE (mean±std) & Avg. bits/step vs. rho（图例轴外底部） ----------
figB = figure('Color','w','Units','inches','Position',[0 0 6.0 4.2]); hold on; grid on; box on;

yyaxis left;
eb = errorbar(rhos, tail_mean, tail_std, '-o','LineWidth',1.8, ...
    'MarkerSize',6,'MarkerFaceColor','w','MarkerEdgeColor','k','Color',[0.1 0.1 0.1]);
ylabel('Tail RMSE (m)','FontName',fontName,'FontSize',fs_lbl);

yyaxis right;
pl = plot(rhos, bits_mean, '--s','LineWidth',1.8,'MarkerSize',6, ...
    'MarkerFaceColor','w','MarkerEdgeColor','k','Color',[0.1 0.45 0.85]);
ylabel('Avg. bits/step','FontName',fontName,'FontSize',fs_lbl);

xlabel('rho (link success probability)','FontName',fontName,'FontSize',fs_lbl);
set(gca,'FontName',fontName,'FontSize',fs_ax,'LineWidth',1, 'XTick',rhos);

yyaxis left
yl = ceil(max(tail_mean + tail_std)*1.10*10)/10; ylim([0, max(0.5, yl)]);
yyaxis right
yr = ceil(max(bits_mean)*1.10); ylim([0, yr]);

lg = legend([eb pl], {'Tail RMSE (mean ± std)','Avg. bits/step'}, ...
       'Location','southeast','Orientation','horizontal', ...
       'Box','on','FontName',fontName,'FontSize',fs_leg, 'Interpreter','none');
export_fig('fig6b_tailrmse_bits_vs_rho'); clear lg

%% ---------- 合并面板：Fig.6(a)(b)（两块各自轴外底部图例） ----------
figC = figure('Color','w','Units','inches','Position',[0 0 7.2 4.4]);
tl = tiledlayout(2,2,'Padding','compact','TileSpacing','compact');  % 多留底部给图例

% (a) 占上方两格
ax1 = nexttile([1 2]); hold(ax1,'on'); grid(ax1,'on'); box(ax1,'on');
for ri=1:numel(rhos)
    plot(ax1, movmean(rmse_mean_t(:,ri),smo),'LineWidth',2,'Color',colors(ri,:));
end
set(ax1,'FontName',fontName,'FontSize',fs_ax,'LineWidth',1,'XLim',[1 T],'XTick',0:100:T);
xlabel(ax1,'Time step, k','FontName',fontName,'FontSize',fs_lbl);
ylabel(ax1,'RMSE over agents (m)','FontName',fontName,'FontSize',fs_lbl);
lg1 = legend(ax1, legLabels, 'Location','southeast','Orientation','horizontal', ...
    'Box','on','FontName',fontName,'FontSize',fs_leg,'Interpreter','none');
text(ax1,0.02,0.95,'(a)','Units','normalized','FontName',fontName,'FontSize',fs_lbl);

% (b) 占下方两格
ax2 = nexttile([1 2]); hold(ax2,'on'); grid(ax2,'on'); box(ax2,'on');
yyaxis(ax2,'left');
errorbar(ax2, rhos, tail_mean, tail_std, '-o','LineWidth',1.8, ...
    'MarkerSize',6,'MarkerFaceColor','w','MarkerEdgeColor','k','Color',[0.1 0.1 0.1]);
ylabel(ax2,'Tail RMSE (m)','FontName',fontName,'FontSize',fs_lbl);
yyaxis(ax2,'right');
plot(ax2, rhos, bits_mean, '--s','LineWidth',1.8,'MarkerSize',6, ...
    'MarkerFaceColor','w','MarkerEdgeColor','k','Color',[0.1 0.45 0.85]);
ylabel(ax2,'Avg. bits/step','FontName',fontName,'FontSize',fs_lbl);
xlabel(ax2,'rho','FontName',fontName,'FontSize',fs_lbl);
set(ax2,'FontName',fontName,'FontSize',fs_ax,'LineWidth',1,'XTick',rhos);
yyaxis(ax2,'left');  ylim([0, max(0.5, yl)]);
yyaxis(ax2,'right'); ylim([0, yr]);
lg2 = legend(ax2, {'Tail RMSE (mean ± std)','Avg. bits/step'}, ...
    'Location','southeast','Orientation','horizontal', ...
    'Box','on','FontName',fontName,'FontSize',fs_leg,'Interpreter','none');
text(ax2,0.02,0.95,'(b)','Units','normalized','FontName',fontName,'FontSize',fs_lbl);

export_fig('fig6_rho_sweep_combined');

% 控制台摘要：含触发率（可写进 caption）
Ttbl = table(rhos(:), tail_mean(:), tail_std(:), bits_mean(:), fire_mean(:), ...
    'VariableNames',{'rho','TailRMSE_mean','TailRMSE_std','AvgBitsPerStep','FiringRate_pct'});
disp('==== Fig.6 summary ====');
disp(Ttbl);
disp('Saved: fig6a_rmse_vs_time_rho.*, fig6b_tailrmse_bits_vs_rho.*, fig6_rho_sweep_combined.*');

%% ================== 内部：单次量化事件仿真 ==================
    function [rmse, bits_sent, fires] = run_quantized_once( ...
            A,Q,R,x0,P0,x_true,pos_all, theta,rho,g_sigma,M,use_CI,kNN,L,DeltaCoeff,cholR)

        N=size(pos_all,2); T=size(pos_all,3);
        xhat=repmat(x0,1,N)+0.5*randn(4,N);
        Pcov=repmat(P0,1,1,N);
        rmse=zeros(T,1); bits_sent=0; fires=0;

        for k=1:T
            % 预测
            for i=1:N
                xhat(:,i)=A*xhat(:,i);
                Pcov(:,:,i)=A*Pcov(:,:,i)*A'+Q;
            end

            % 本地量测/触发/更新/广播
            inbox=cell(1,N);
            for i=1:N
                [yi,hfun,H]=meas_rb(x_true(:,k), xhat(:,i), pos_all(:,i,k));
                yi=yi+cholR*randn(2,1);
                ypred=hfun(xhat(:,i));
                eps_i=yi-ypred;  eps_i(2)=wrapToPiLocal(eps_i(2));
                S_i=H*Pcov(:,:,i)*H'+R;
                nis=eps_i'*(S_i\eps_i);

                send_now=(k<=M)||(nis>theta);
                if send_now
                    fires = fires + 1;

                    if k<=M
                        eps_t=eps_i; Dv=[0;0]; bits_sent=bits_sent+2*32;
                    else
                        Dv=DeltaCoeff * sqrt(max(diag(S_i),1e-12));
                        eps_t=midtread_quant(eps_i,Dv,L);
                        bits_sent=bits_sent+2*ceil(log2(2*L+1));
                    end

                    [xhat(:,i),Pcov(:,:,i)] = mlq_update_approx( ...
                        xhat(:,i),Pcov(:,:,i),H,R,eps_t,g_sigma,Dv);

                    % 广播（可能丢包）
                    for j=1:N
                        if j==i, continue; end
                        if rand<rho
                            inbox{j}{end+1}=struct('H',H,'eps',eps_t,'Delta',Dv);
                        end
                    end
                end
            end

            % 接收并更新
            for j=1:N
                pkts=inbox{j}; if isempty(pkts), continue; end
                for p=1:numel(pkts)
                    H=pkts{p}.H; ep=pkts{p}.eps; Dv=pkts{p}.Delta;
                    [xhat(:,j),Pcov(:,:,j)] = mlq_update_approx( ...
                        xhat(:,j),Pcov(:,:,j),H,R,ep,g_sigma,Dv);
                end
            end

            % CI 融合
            if use_CI
                for j=1:N
                    idx=unique(mod((j-1)+(-kNN:kNN),N)+1); idx(idx==j)=[];
                    for ni=idx
                        [xhat(:,j),Pcov(:,:,j)] = ci_fuse(xhat(:,j),Pcov(:,:,j),xhat(:,ni),Pcov(:,:,ni));
                    end
                end
            end

            % 记录 RMSE
            e=xhat - x_true(:,k);
            rmse(k)=sqrt(mean(sum(reshape(e([1,3],:),2,[]).^2,1)));
        end
    end
end

%% ================== Helpers ==================
function [A,f] = f_cv(dt)
A=[1 dt 0 0; 0 1 0 0; 0 0 1 dt; 0 0 0 1]; f=@(x)A*x;
end
function [yi,h,H] = meas_rb(xtrue, xpred, sensorPos)
dx = xtrue(1)-sensorPos(1); dy = xtrue(3)-sensorPos(2);
r = sqrt(dx^2+dy^2); b = atan2(dy,dx); yi = [r;b];
dxp=xpred(1)-sensorPos(1); dyp=xpred(3)-sensorPos(2); rp=sqrt(dxp^2+dyp^2)+1e-9;
h = @(x)[ sqrt((x(1)-sensorPos(1))^2 + (x(3)-sensorPos(2))^2);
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
function r = deg2radLocal(d), r = (pi/180) * d; end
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
