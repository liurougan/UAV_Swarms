function make_fig5_robust_gsigma_crn_opt()
% Fig.5 — Robustness vs gain perturbation g_sigma（CRN+稳健判据+右上图例）
% 扫描 g_sigma∈{0,0.0025,0.005,0.01,0.02}；MC=24（可改32）
% 左轴：尾段 RMSE（最后100步，mean±std）；右轴：发散率（%）
% 发散判据：RMSE>8 m 连续 >=5 步
% 导出：fig5_robust_gsigma.*、fig5_robust_gsigma_bw.*、fig5_robust_gsigma_points.csv
rng(1);

%% ---------- Baseline（与前文图保持一致） ----------
N  = 8;   T = 600;   dt = 0.1;
[A,f] = f_cv(dt);
Q  = diag([0.02 0.2 0.02 0.2]);
R  = diag([3.0^2, (deg2radLocal(2.0))^2]);
x0 = [0;1; 0;0.5];    P0 = 10*eye(4);

Rring = 100;  w = 0.02;
phi    = linspace(0,2*pi,N+1); phi(end)=[];
uavPos = @(k) [Rring*cos(w*k*dt+phi); Rring*sin(w*k*dt+phi)]; % 2xN

alpha   = 0.15;  theta = chi2_threshold(2, 1-alpha);
rho     = 0.9;   M = 80;                 % 暖启动，不量化
use_CI  = true;  kNN = 3;                % CI 开启
L = 9;        DeltaBaseScale = 0.25;     % 量化参数（主文一致）

glist = [0 0.0025 0.005 0.01 0.02];
MC    = 24;                              % 建议 24 或 32

fontName='Times New Roman'; fs_ax=11; fs_lbl=12; fs_leg=10;

%% ---------- CRN：预生成 MC 条轨迹（所有 g_sigma 共享） ----------
cholQ = chol(Q,'lower'); cholR = chol(R,'lower');
xTrueList = cell(MC,1); posList = cell(MC,1);
for m = 1:MC
    rng(2000 + m);                                  % 固定每条轨迹的种子
    x_true = zeros(4,T); x_true(:,1) = x0;
    for k=2:T, x_true(:,k) = f(x_true(:,k-1)) + cholQ*randn(4,1); end
    pos_all = zeros(2,N,T);
    for k=1:T, pos_all(:,:,k) = uavPos(k); end
    xTrueList{m} = x_true; posList{m} = pos_all;
end

%% ---------- Monte Carlo 扫描（复用轨迹 + 同步随机噪声/丢包序列） ----------
tail_mean = zeros(size(glist));
tail_std  = zeros(size(glist));
div_rate  = zeros(size(glist));
bits_mean = zeros(size(glist));

for gi = 1:numel(glist)
    g_sigma = glist(gi);
    tails=[]; divs=0; bits_acc=[];

    for m=1:MC
        % —— 关键：各 g_sigma 复用同一条轨迹 & 同一随机序列（CRN）——
        rng(4000 + m);  % 固定measurement noise/丢包序列，不随 g_sigma 变
        x_true  = xTrueList{m};
        pos_all = posList{m};

        [rmse, bits_sent] = run_quantized_once( ...
            A,Q,R,x0,P0,x_true,pos_all, ...
            theta,rho,g_sigma,M,use_CI,kNN,L,DeltaBaseScale,cholR);

        tail = mean(rmse((T-99):T));
        tails(end+1)=tail; %#ok<AGROW>
        bits_acc(end+1)=bits_sent/T; %#ok<AGROW>

        % 稳健发散判据：RMSE>8 m 连续 >=5 步
        thresh = 8;  runlen = 5;
        is_div = any(conv(double(rmse > thresh), ones(runlen,1), 'valid') >= runlen);
        if any(isnan(rmse)) || is_div
            divs = divs + 1;
        end
    end
    tail_mean(gi)=mean(tails);
    tail_std(gi) =std(tails);
    div_rate(gi) =100*divs/MC;
    bits_mean(gi)=mean(bits_acc);
end

%% ---------- 画图（彩色，投稿版；图例右上角） ----------
figure('Color','w','Units','inches','Position',[0 0 6.0 4.0]); hold on; grid on; box on;

% 左轴：RMSE（误差棒，mean±std）
yyaxis left;
eb = errorbar(glist, tail_mean, tail_std, '-o', ...
    'LineWidth',1.8, 'MarkerSize',6, 'MarkerFaceColor','w', 'MarkerEdgeColor','k');
set(eb,'CapSize',4);
ylabel('Tail RMSE (m)','FontName',fontName,'FontSize',fs_lbl);

% 右轴：发散率（%）
yyaxis right;
pr = plot(glist, div_rate, '--s', 'LineWidth',1.8, 'MarkerSize',6, ...
          'MarkerFaceColor','w', 'MarkerEdgeColor','k');
ylabel('Divergence rate (%)','FontName',fontName,'FontSize',fs_lbl);

% 轴/刻度/图例
xlabel('g_\sigma','FontName',fontName,'FontSize',fs_lbl);
set(gca,'FontName',fontName,'FontSize',fs_ax,'LineWidth',1, 'XTick',glist);

yyaxis left
yl = ceil(max(tail_mean + tail_std)*1.10*10)/10;   % 上沿留 10%
ylim([0, max(0.5, yl)]);
yyaxis right
yr = max(5, ceil(max(div_rate)*1.10));             % 上沿留 10%
ylim([0, yr]);

legend([eb pr], {'Tail RMSE (mean ± std)','Divergence rate'}, ...
       'Location','southeast','Box','on','FontName',fontName,'FontSize',fs_leg, ...
       'Interpreter','none');                       % 右上角；± 直接显示

export_fig('fig5_robust_gsigma');

%% ---------- 黑白打印友好版（线型区分；图例右上角） ----------
figure('Color','w','Units','inches','Position',[0 0 6.0 4.0]); hold on; grid on; box on;
yyaxis left
eb_bw = errorbar(glist, tail_mean, tail_std, 'k-o', 'LineWidth',1.8, ...
                 'MarkerSize',6, 'MarkerFaceColor','w', 'CapSize',4);
ylabel('Tail RMSE (m)','FontName',fontName,'FontSize',fs_lbl);
yyaxis right
plot(glist, div_rate, 'k--s', 'LineWidth',1.8, 'MarkerSize',6, 'MarkerFaceColor','w');
ylabel('Divergence rate (%)','FontName',fontName,'FontSize',fs_lbl);
xlabel('g_\sigma','FontName',fontName,'FontSize',fs_lbl);
set(gca,'FontName',fontName,'FontSize',fs_ax,'LineWidth',1, 'XTick',glist);
yyaxis left;  ylim([0, max(0.5, yl)]);
yyaxis right; ylim([0, yr]);
legend({'Tail RMSE (mean ± std)','Divergence rate'}, ...
       'Location','southeast','Box','on','FontName',fontName,'FontSize',fs_leg,'Interpreter','none');
export_fig('fig5_robust_gsigma_bw');

%% ---------- 导出数据表（CSV） ----------
Ttbl = table(glist(:), tail_mean(:), tail_std(:), div_rate(:), bits_mean(:), ...
    'VariableNames',{'g_sigma','TailRMSE_mean','TailRMSE_std','DivergenceRate_pct','AvgBitsPerStep'});
writetable(Ttbl, 'fig5_robust_gsigma_points.csv');

% 控制台摘要（便于写caption/正文）
disp('==== Fig.5 summary ====');
disp(Ttbl);
disp('Saved: fig5_robust_gsigma.*, fig5_robust_gsigma_bw.*, fig5_robust_gsigma_points.csv');

%% ================== 内部：单次量化事件仿真 ==================
    function [rmse, bits_sent] = run_quantized_once( ...
            A,Q,R,x0,P0,x_true,pos_all, theta,rho,g_sigma,M,use_CI,kNN,L,DeltaCoeff,cholR)

        N=size(pos_all,2); T=size(pos_all,3);
        xhat=repmat(x0,1,N)+0.5*randn(4,N);
        Pcov=repmat(P0,1,1,N);
        rmse=zeros(T,1); bits_sent=0;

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

%% ================== 通用工具函数 ==================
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
SigmaQ_add=diag((Delta_vec(:).^2)/12);           % 量化噪声
S=H*P*H'+R+SigmaQ_add;
K=(P*H')/S;
G=g_sigma * randn(size(K));                      % 增益扰动鲁棒项
Kt=K+G;
x=x+Kt*eps_tilde;
I=eye(size(P));
P=(I-Kt*H)*P*(I-Kt*H)'+Kt*(R+SigmaQ_add)*Kt';   % Joseph form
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
