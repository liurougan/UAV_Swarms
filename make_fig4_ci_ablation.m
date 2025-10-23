function make_fig4_ci_ablation()
% Fig.4 — CI ablation: Quantized-event w/ CI vs w/o CI
% 生成：
%   fig4_ci_curves.[png/pdf/eps]   — (a) RMSE vs. time（自动收紧到95%分位）
%   fig4_ci_bars.[png/pdf/eps]     — (b) Tail RMSE & Firing rate（并排）
%   fig4_ci_combined.[png/pdf/eps] — (a)(b) 合并面板
rng(1);

%% ---------- Baseline（与前文一致） ----------
N  = 8;   T = 600;   dt = 0.1;
[A,f] = f_cv(dt);
Q  = diag([0.02 0.2 0.02 0.2]);
R  = diag([3.0^2, (deg2radLocal(2.0))^2]);
x0 = [0;1; 0;0.5];    P0 = 10*eye(4);

Rring = 100;  w = 0.02;
phi    = linspace(0,2*pi,N+1); phi(end)=[];
uavPos = @(k) [Rring*cos(w*k*dt+phi); Rring*sin(w*k*dt+phi)]; % 2xN

alpha   = 0.15;  theta = chi2_threshold(2, 1-alpha);
rho     = 0.9;   g_sigma = 0.005;   % 增益扰动强度
M       = 80;    use_CI_default = true;  kNN = 3;

% 量化参数（主文一致）
L = 9;  DeltaBaseScale = 0.25;

% 字体/风格
fontName='Times New Roman'; fs_ax=11; fs_lbl=12; fs_leg=10; smo=7;

% 预计算真值与传感器位置（两设置共用，公平）
cholQ = chol(Q,'lower');  cholR = chol(R,'lower');
x_true = zeros(4,T); x_true(:,1)=x0;
for k=2:T, x_true(:,k)=f(x_true(:,k-1))+cholQ*randn(4,1); end
pos_all = zeros(2,N,T); for k=1:T, pos_all(:,:,k)=uavPos(k); end

%% ---------- 两个设置：Quantized（no CI）vs Quantized（with CI） ----------
S_noCI.use_CI = false;
S_CI  .use_CI = true ;

R_noCI = run_quantized(S_noCI);
R_CI   = run_quantized(S_CI);

% 控制台摘要
tail = (T-99):T; m=@(z)mean(z(tail)); s=@(z)std(z(tail));
fprintf('\n==== Fig.4 (CI ablation) over %d steps, %d agents ====\n', T, N);
fprintf('Quantized w/o CI: tail RMSE = %.2f±%.2f m | firing = %.2f%% | bits/step ≈ %.1f\n', ...
        m(R_noCI.rmse), s(R_noCI.rmse), 100*R_noCI.fires/(T*N), R_noCI.bits/T);
fprintf('Quantized w/  CI: tail RMSE = %.2f±%.2f m | firing = %.2f%% | bits/step ≈ %.1f\n\n', ...
        m(R_CI.rmse), s(R_CI.rmse), 100*R_CI.fires/(T*N),  R_CI.bits/T);

%% ---------- (a) RMSE vs. time（单图，95%分位自适应上限） ----------
c1 = [0.85 0.40 0.20];   % no CI
c2 = [0.10 0.45 0.85];   % with CI

figure('Color','w','Units','inches','Position',[0 0 6.0 4.0]); hold on; grid on; box on;
p1 = plot(movmean(R_noCI.rmse, smo), 'Color', c1, 'LineWidth', 2);
p2 = plot(movmean(R_CI.rmse,   smo), 'Color', c2, 'LineWidth', 2);
set(gca,'FontName',fontName,'FontSize',fs_ax,'LineWidth',1, ...
        'XLim',[1 T], 'XTick',0:100:T);
xlabel('Time step, k','FontName',fontName,'FontSize',fs_lbl);
ylabel('RMSE over agents (m)','FontName',fontName,'FontSize',fs_lbl);

% —— 自适应上限：取两条曲线的95%分位并留15%余量 —— 
all_rmse = [movmean(R_noCI.rmse,smo); movmean(R_CI.rmse,smo)];
ymax = prctile(all_rmse,95)*1.15;
ylim([0, max(0.5, ymax)]);

legend([p1 p2], {'Quantized (no CI)','Quantized (with CI)'}, ...
       'Location','northwest','Box','on','FontName',fontName,'FontSize',fs_leg, ...
       'Interpreter','none');
export_fig('fig4_ci_curves');

%% ---------- (b) Bars：Tail RMSE & Firing rate（并排） ----------
tail_noCI = m(R_noCI.rmse); tail_CI = m(R_CI.rmse);
fire_noCI = 100*R_noCI.fires/(T*N); fire_CI = 100*R_CI.fires/(T*N);

figure('Color','w','Units','inches','Position',[0 0 6.0 3.2]);
tiledlayout(1,2,'Padding','compact','TileSpacing','compact');

% 左：尾段 RMSE
nexttile; hold on; box on; grid on;
bar([1 2],[tail_noCI tail_CI], 0.6, 'FaceColor',[0.35 0.35 0.35]);
set(gca,'XTick',1:2,'XTickLabel',{'no CI','CI'});
ylabel('Tail RMSE (m)','FontName',fontName,'FontSize',fs_lbl);
set(gca,'FontName',fontName,'FontSize',fs_ax,'LineWidth',1);
ylim([0, max(0.5, max([tail_noCI, tail_CI])*1.35)]);

% 右：触发率（%）
nexttile; hold on; box on; grid on;
bar([1 2],[fire_noCI fire_CI], 0.6, 'FaceColor',[0.60 0.60 0.60]);
set(gca,'XTick',1:2,'XTickLabel',{'no CI','CI'});
ylabel('Firing rate (%)','FontName',fontName,'FontSize',fs_lbl);
set(gca,'FontName',fontName,'FontSize',fs_ax,'LineWidth',1);
ylim([0, max(10, max([fire_noCI, fire_CI])*1.35)]);

export_fig('fig4_ci_bars');

%% ---------- 合并面板：(a) 曲线 + (b) 指标 ----------
figure('Color','w','Units','inches','Position',[0 0 7.0 3.6]);
tiledlayout(1,2,'Padding','compact','TileSpacing','compact');

% (a) 曲线
ax1 = nexttile; hold(ax1,'on'); grid(ax1,'on'); box(ax1,'on');
plot(ax1, movmean(R_noCI.rmse,smo),'Color',c1,'LineWidth',2);
plot(ax1, movmean(R_CI.rmse,  smo),'Color',c2,'LineWidth',2);
set(ax1,'FontName',fontName,'FontSize',fs_ax,'LineWidth',1,'XLim',[1 T],'XTick',0:100:T);
xlabel(ax1,'Time step, k','FontName',fontName,'FontSize',fs_lbl);
ylabel(ax1,'RMSE over agents (m)','FontName',fontName,'FontSize',fs_lbl);
% 同样收紧 y 轴
all_rmse2 = [movmean(R_noCI.rmse,smo); movmean(R_CI.rmse,smo)];
ymax2 = prctile(all_rmse2,95)*1.15; ylim(ax1,[0, max(0.5, ymax2)]);
legend(ax1, {'Quantized (no CI)','Quantized (with CI)'}, ...
       'Location','northwest','Box','on','FontName',fontName,'FontSize',fs_leg, ...
       'Interpreter','none');
text(ax1,0.02,0.95,'(a)','Units','normalized','FontName',fontName,'FontSize',fs_lbl);

% (b) 指标并排（左：RMSE；右：Firing %，双轴）
ax2 = nexttile; hold(ax2,'on'); grid(ax2,'on'); box(ax2,'on');
xx = [1 2];
yyaxis(ax2,'left');
b1 = bar(ax2, xx-0.12, [tail_noCI tail_CI], 0.24, 'FaceColor',[0.35 0.35 0.35]); %#ok<NASGU>
ylabel(ax2,'Tail RMSE (m)','FontName',fontName,'FontSize',fs_lbl);
yyaxis(ax2,'right');
b2 = bar(ax2, xx+0.12, [fire_noCI fire_CI], 0.24, 'FaceColor',[0.60 0.60 0.60]); %#ok<NASGU>
ylabel(ax2,'Firing rate (%)','FontName',fontName,'FontSize',fs_lbl);
set(ax2,'XTick',xx,'XTickLabel',{'no CI','CI'},'FontName',fontName,'FontSize',fs_ax,'LineWidth',1);
yyaxis(ax2,'left');  ylim(ax2,[0, max(0.5, max([tail_noCI, tail_CI])*1.35)]);
yyaxis(ax2,'right'); ylim(ax2,[0, max(10,  max([fire_noCI, fire_CI])*1.35)]);
text(ax2,0.02,0.95,'(b)','Units','normalized','FontName',fontName,'FontSize',fs_lbl);

export_fig('fig4_ci_combined');

disp('Saved: fig4_ci_curves.*, fig4_ci_bars.*, fig4_ci_combined.*');

%% ================== 内部：量化事件估计（开/关 CI） ==================
    function Rm = run_quantized(S)
        use_CI = S.use_CI;

        xhat = repmat(x0,1,N) + 0.5*randn(4,N);
        Pcov = repmat(P0,1,1,N);
        rmse = zeros(T,1); fires = 0; bits_sent = 0;

        for k=1:T
            pos = pos_all(:,:,k);

            % 预测
            for i=1:N
                xhat(:,i)   = A*xhat(:,i);
                Pcov(:,:,i) = A*Pcov(:,:,i)*A' + Q;
            end

            % 本地量测/触发/更新/广播
            inbox = cell(1,N);
            for i=1:N
                [yi,hfun,H] = meas_rb(x_true(:,k), xhat(:,i), pos(:,i));
                yi = yi + cholR*randn(2,1);
                ypred = hfun(xhat(:,i));
                eps_i = yi - ypred;  eps_i(2) = wrapToPiLocal(eps_i(2));
                S_i   = H*Pcov(:,:,i)*H' + R;
                nis   = eps_i' * (S_i \ eps_i);

                send_now = (k<=M) || (nis>theta);
                if send_now
                    fires = fires + 1;

                    if k<=M
                        eps_t = eps_i; Dv=[0;0]; bits_sent = bits_sent + 2*32;
                    else
                        Dv   = DeltaBaseScale * sqrt(max(diag(S_i),1e-12));
                        eps_t= midtread_quant(eps_i, Dv, L);
                        bits_sent = bits_sent + 2*ceil(log2(2*L+1));
                    end

                    [xhat(:,i), Pcov(:,:,i)] = mlq_update_approx( ...
                        xhat(:,i), Pcov(:,:,i), H, R, eps_t, g_sigma, Dv);

                    % 广播（带丢包）
                    for j=1:N
                        if j==i, continue; end
                        if rand < rho
                            inbox{j}{end+1} = struct('H',H,'eps',eps_t,'Delta',Dv);
                        end
                    end
                end
            end

            % 接收并顺序更新
            for j=1:N
                pkts = inbox{j}; if isempty(pkts), continue; end
                for p=1:numel(pkts)
                    H   = pkts{p}.H; ep = pkts{p}.eps; Dv = pkts{p}.Delta;
                    [xhat(:,j), Pcov(:,:,j)] = mlq_update_approx( ...
                        xhat(:,j), Pcov(:,:,j), H, R, ep, g_sigma, Dv);
                end
            end

            % CI 融合（可开关）
            if use_CI
                for j=1:N
                    idx = unique(mod((j-1)+(-kNN:kNN), N)+1); idx(idx==j)=[];
                    for ni = idx
                        [xhat(:,j), Pcov(:,:,j)] = ci_fuse(xhat(:,j), Pcov(:,:,j), xhat(:,ni), Pcov(:,:,ni));
                    end
                end
            end

            % 记录 RMSE（位置均方根）
            e = xhat - x_true(:,k);
            rmse(k) = sqrt(mean(sum(reshape(e([1,3],:),2,[]).^2,1)));
        end

        Rm.rmse  = rmse;
        Rm.fires = fires;
        Rm.bits  = bits_sent;
    end
end

%% ================== 工具函数 ==================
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
SigmaQ_add=diag((Delta_vec(:).^2)/12);           % 量化噪声校正
S=H*P*H'+R+SigmaQ_add;
K=(P*H')/S;
G=g_sigma * randn(size(K));                      % 鲁棒扰动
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
% 统一导出 png/pdf/eps（不依赖第三方工具箱）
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
