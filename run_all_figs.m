function run_all_figs()
% Generate 6 core + 2 supplemental figures for OCAM manuscript
rng(1);

%% ====== Default scenario (same as your clean pub settings) ======
P = default_params();    % struct with model, network, quant, plotting

%% ====== Fig.1: RMSE vs time (color + BW, no in-figure title) ======
R1 = simulate_case(P);   % run once with default (includes all three methods)
plot_fig1_rmse(R1, P);   % saves fig1_rmse_color/bw

%% ====== Fig.2: Bit–Accuracy curve (sweep L, DeltaBaseScale) ======
Ls = [3 5 7];
Ds = [0.4 0.6 0.8 1.0 1.2];
R2 = sweep_bit_accuracy(P, Ls, Ds);
plot_fig2_bitacc(R2);

%% ====== Fig.3: Trigger rate & AoI histograms (Quantized-event) ======
plot_fig3_hist(R1);      % uses AoI/trigger logs from the default run

%% ====== Fig.4: CI ablation (on/off) ======
R4_on  = R1;                         % already with CI on
P_noCI = P; P_noCI.use_CI = false;
R4_off = simulate_case(P_noCI);
plot_fig4_ci_ablation(R4_on, R4_off, P);

%% ====== Fig.5: Robustness to gain perturbation g_sigma ======
glist = [0 0.0025 0.005 0.01 0.02];
R5 = sweep_gain_noise(P, glist, 8); % 8 MC trials per setting
plot_fig5_robust(R5, glist);

%% ====== Fig.6: Packet success rate rho scan ======
rhos = [0.6 0.75 0.9];
R6 = sweep_rho(P, rhos);
plot_fig6_rho(R6, rhos);

%% ====== Fig.S1: Trigger threshold (1-alpha) scan ======
alphas = 1 - [0.80 0.85 0.90 0.95];  % alpha = 0.2,0.15,0.1,0.05
R7 = sweep_alpha(P, alphas);
plot_figS1_alpha(R7, 1-alphas);

%% ====== Fig.S2: Topology sensitivity (kNN) ======
klist = [1 2 3];
R8 = sweep_kNN(P, klist);
plot_figS2_kNN(R8, klist);

disp('All figures generated.');
end

%% ===================== Core Simulation =====================
function P = default_params()
P.N  = 8; P.T = 600; P.dt = 0.1;
P.Q  = diag([0.02 0.2 0.02 0.2]);
P.R  = diag([3.0^2, (deg2radLocal(2.0))^2]);
P.x0 = [0;1; 0;0.5]; P.P0 = 10*eye(4);
P.Rring = 100; P.w = 0.02;
P.alpha = 0.15; P.theta = chi2_threshold(2, 1-P.alpha);
P.rho = 0.9; P.g_sigma = 0.005; P.M = 80;
P.use_CI = true; P.kNN = 3;
P.L = 9; P.DeltaBaseScale = 0.25;
P.fontName = 'Times New Roman'; P.fs_ax=11; P.fs_lbl=12; P.fs_leg=10; P.smo=7;
end

function R = simulate_case(P)
% One full run with default params; returns logs for methods: C/E/Q
N=P.N; T=P.T; dt=P.dt; [A,f]=f_cv(dt);
Q=P.Q; Rm=P.R; x0=P.x0; P0=P.P0;

cholQ=chol(Q,'lower'); cholR=chol(Rm,'lower');
phi=linspace(0,2*pi,N+1); phi(end)=[];
uavPos=@(k)[P.Rring*cos(P.w*k*dt+phi); P.Rring*sin(P.w*k*dt+phi)];

% truth & positions
x_true=zeros(4,T); x_true(:,1)=x0;
for k=2:T, x_true(:,k)=f(x_true(:,k-1))+cholQ*randn(4,1); end
pos_all=zeros(2,N,T); for k=1:T, pos_all(:,:,k)=uavPos(k); end

% ---- Centralized EKF ----
x_c=x0; Pc=P0; rmse_c=zeros(T,1);
for k=1:T
    x_c=A*x_c; Pc=A*Pc*A'+Q;
    Hs=[]; ys=[]; hs=[];
    for i=1:N
        [yi,hfun,Hi]=meas_rb(x_true(:,k),x_c,pos_all(:,i,k));
        yi=yi+cholR*randn(2,1);
        Hs=[Hs;Hi]; ys=[ys;yi]; hs=[hs;hfun(x_c)];
    end
    eps_c=ys-hs; for idx=2:2:(2*N), eps_c(idx)=wrapToPiLocal(eps_c(idx)); end
    S=Hs*Pc*Hs'+kron(eye(N),Rm); K=(Pc*Hs')/S;
    x_c=x_c+K*eps_c; I=eye(4);
    Pc=(I-K*Hs)*Pc*(I-K*Hs)'+K*kron(eye(N),Rm)*K';
    e=x_c-x_true(:,k); rmse_c(k)=norm(e([1,3]));
end

% ---- Distributed (Event no-quant & Quant) ----
[rmse_e, fire_e, bits_e, aoi_e] = distributed_run(false);
[rmse_q, fire_q, bits_q, aoi_q] = distributed_run(true);

% tail stats
tail=(T-99):T; m=@(z)mean(z(tail)); s=@(z)std(z(tail));
R.rmse_c=rmse_c; R.rmse_e=rmse_e; R.rmse_q=rmse_q;
R.tail_c=[m(rmse_c) s(rmse_c)];
R.tail_e=[m(rmse_e) s(rmse_e)];
R.tail_q=[m(rmse_q) s(rmse_q)];
R.fire_e=fire_e; R.fire_q=fire_q; R.bits_e=bits_e; R.bits_q=bits_q;
R.aoi_e=aoi_e; R.aoi_q=aoi_q; R.P=P; R.x_true=x_true;

    function [rmse, fires, bits_sent, aoi_hist] = distributed_run(use_quant)
        xhat=repmat(x0,1,N)+0.5*randn(4,N);
        Pcov=repmat(P0,1,1,N);
        rmse=zeros(T,1); fires=0; bits_sent=0; aoi_hist=[];
        last_sent=-inf(1,N);  % last time a sender broadcasted
        for k=1:T
            pos=pos_all(:,:,k);
            for i=1:N, xhat(:,i)=A*xhat(:,i); Pcov(:,:,i)=A*Pcov(:,:,i)*A'+Q; end
            inbox=cell(1,N);
            for i=1:N
                [yi,hfun,H]=meas_rb(x_true(:,k),xhat(:,i),pos(:,i));
                yi=yi+cholR*randn(2,1);
                ypred=hfun(xhat(:,i)); eps_i=yi-ypred; eps_i(2)=wrapToPiLocal(eps_i(2));
                S_i=H*Pcov(:,:,i)*H'+Rm; nis=eps_i'*(S_i\eps_i);
                send_now=(k<=P.M)||(nis>P.theta);
                if send_now
                    fires=fires+1; last_sent(i)=k;
                    if use_quant
                        if k<=P.M, eps_t=eps_i; Dv=[0;0]; bits_sent=bits_sent+2*32;
                        else, Dv=P.DeltaBaseScale*sqrt(max(diag(S_i),1e-12)); eps_t=midtread_quant(eps_i,Dv,P.L); bits_sent=bits_sent+2*ceil(log2(2*P.L+1));
                        end
                    else
                        eps_t=eps_i; Dv=[0;0]; bits_sent=bits_sent+2*32;
                    end
                    [xhat(:,i),Pcov(:,:,i)]=mlq_update_approx(xhat(:,i),Pcov(:,:,i),H,Rm,eps_t,P.g_sigma,Dv);
                    for j=1:N
                        if j==i, continue; end
                        if rand<P.rho
                            inbox{j}{end+1}=struct('H',H,'eps',eps_t,'Delta',Dv,'sent_time',k,'sender',i);
                        end
                    end
                end
            end
            % receive
            for j=1:N
                pkts=inbox{j}; if isempty(pkts), continue; end
                for p=1:numel(pkts)
                    H=pkts{p}.H; ep=pkts{p}.eps; Dv=pkts{p}.Delta;
                    [xhat(:,j),Pcov(:,:,j)]=mlq_update_approx(xhat(:,j),Pcov(:,:,j),H,Rm,ep,P.g_sigma,Dv);
                    % AoI: age of the sender's info when received
                    aoi_hist(end+1)=k - pkts{p}.sent_time; %#ok<AGROW>
                end
            end
            % CI
            if P.use_CI
                for j=1:N
                    idx=unique(mod((j-1)+(-P.kNN:P.kNN),N)+1); idx(idx==j)=[];
                    for ni=idx
                        [xhat(:,j),Pcov(:,:,j)]=ci_fuse(xhat(:,j),Pcov(:,:,j),xhat(:,ni),Pcov(:,:,ni));
                    end
                end
            end
            e=xhat - x_true(:,k); rmse(k)=sqrt(mean(sum(reshape(e([1,3],:),2,[]).^2,1)));
        end
    end
end

%% ===================== Sweeps & Plots =====================
function R2 = sweep_bit_accuracy(P, Ls, Ds)
R2 = []; ii=1;
for L=Ls
  for d=Ds
    P2=P; P2.L=L; P2.DeltaBaseScale=d;
    R = simulate_case(P2);
    R2(ii).L=L; R2(ii).Delta=d;
    R2(ii).bits = R.bits_q / P2.T;
    R2(ii).rmse = R.tail_q(1);
    ii=ii+1;
  end
end
end

function plot_fig2_bitacc(R2)
% group by L
Ls = unique([R2.L]); markers = {'o','s','^','d','v','>'};
figure('Color','w','Units','inches','Position',[0 0 6.0 4.0]); hold on; grid on; box on;
for i=1:numel(Ls)
    idx = [R2.L]==Ls(i);
    bits = [R2(idx).bits]; rmse=[R2(idx).rmse];
    plot(bits, rmse, '-o','LineWidth',1.8,'Marker',markers{1+mod(i-1,numel(markers))});
end
xlabel('Average bits per step'); ylabel('Tail RMSE (m)');
legend(cellstr("L="+string(Ls)),'Location','northeast');
export_fig('fig2_bit_accuracy');
end

function plot_fig3_hist(R1)
% Trigger histogram (quant) & AoI histogram (quant)
edges1=0:10:R1.P.T;  % triggers per step distribution (approx via packet count)
% For triggers, we only have total fires; histogram意义有限，改为每步均值粗略估计
% 更直观：直接画 AoI 直方图
figure('Color','w','Units','inches','Position',[0 0 6.0 4.0]);
histogram(R1.aoi_q, 'BinWidth',1); grid on; box on;
xlabel('AoI (steps)'); ylabel('Count'); title('AoI distribution (Quantized-event)');
export_fig('fig3_hist_aoi');

% Trigger rate bar (quant & no-quant)
figure('Color','w','Units','inches','Position',[0 0 5.0 3.2]);
bar([100*R1.fire_e/(R1.P.T*R1.P.N), 100*R1.fire_q/(R1.P.T*R1.P.N)]); grid on; box on;
set(gca,'XTickLabel',{'Event (no quant)','Quantized (ours)'});
ylabel('Firing rate (%)');
export_fig('fig3_hist_trigger');
end

function plot_fig4_ci_ablation(Ron, Roff, P)
% curves
figure('Color','w','Units','inches','Position',[0 0 6.0 4.0]); hold on; grid on; box on;
plot(movmean(Roff.rmse_q,P.P.smo),'--','LineWidth',2);
plot(movmean(Ron.rmse_q, P.P.smo),'-','LineWidth',2);
xlabel('Time step, k'); ylabel('RMSE (m)');
legend({'Quantized (no CI)','Quantized (with CI)'},'Location','northeast');
export_fig('fig4_ci_curves');

% bars
tail_on = Ron.tail_q(1); tail_off = Roff.tail_q(1);
fire_on = 100*Ron.fire_q/(P.T*P.N); fire_off = 100*Roff.fire_q/(P.T*P.N);
figure('Color','w','Units','inches','Position',[0 0 6.0 3.2]); 
subplot(1,2,1); bar([tail_off tail_on]); title('Tail RMSE'); ylabel('m'); set(gca,'XTickLabel',{'no CI','CI'}); grid on; box on;
subplot(1,2,2); bar([fire_off fire_on]); title('Firing rate'); ylabel('%'); set(gca,'XTickLabel',{'no CI','CI'}); grid on; box on;
export_fig('fig4_ci_bars');
end

function R5 = sweep_gain_noise(P, glist, MC)
R5.bits=zeros(size(glist)); R5.rmse=zeros(size(glist)); R5.div=zeros(size(glist));
for i=1:numel(glist)
    P2=P; P2.g_sigma=glist(i);
    tail=[]; diverged=0; bits=[];
    for m=1:MC
        R = simulate_case(P2);
        tail(end+1)=R.tail_q(1); %#ok<AGROW>
        bits(end+1)=R.bits_q/P2.T; %#ok<AGROW>
        if any(isnan(R.rmse_q)) || max(R.rmse_q)>10, diverged=diverged+1; end
    end
    R5.rmse(i)=mean(tail); R5.bits(i)=mean(bits); R5.div(i)=100*diverged/MC;
end
end

function plot_fig5_robust(R5, glist)
figure('Color','w','Units','inches','Position',[0 0 6.0 4.0]); grid on; box on; hold on;
yyaxis left; plot(glist, R5.rmse,'-o','LineWidth',1.8); ylabel('Tail RMSE (m)');
yyaxis right; plot(glist, R5.div,'--s','LineWidth',1.8); ylabel('Divergence rate (%)');
xlabel('g_\sigma'); legend({'Tail RMSE','Divergence rate'},'Location','northwest');
export_fig('fig5_robust_gsigma');
end

function R6 = sweep_rho(P, rhos)
for i=1:numel(rhos)
    P2=P; P2.rho=rhos(i);
    R = simulate_case(P2);
    R6(i).rho=rhos(i);
    R6(i).rmse=R.tail_q(1);
    R6(i).bits=R.bits_q/P2.T;
end
end

function plot_fig6_rho(R6, rhos)
rmse=arrayfun(@(x)x.rmse,R6);
bits=arrayfun(@(x)x.bits,R6);
figure('Color','w','Units','inches','Position',[0 0 6.0 4.0]); hold on; grid on; box on;
yyaxis left; plot(rhos, rmse,'-o','LineWidth',1.8); ylabel('Tail RMSE (m)');
yyaxis right; plot(rhos, bits,'--s','LineWidth',1.8); ylabel('Avg bits/step');
xlabel('Link success probability \rho');
export_fig('fig6_rho_scan');
end

function R7 = sweep_alpha(P, alphas)
for i=1:numel(alphas)
    P2=P; P2.alpha=alphas(i); P2.theta=chi2_threshold(2,1-P2.alpha);
    R = simulate_case(P2);
    R7(i).alpha=alphas(i);
    R7(i).firing=100*R.fire_q/(P2.T*P2.N);
    R7(i).rmse=R.tail_q(1);
end
end

function plot_figS1_alpha(R7, confs)
firing=[R7.firing]; rmse=[R7.rmse];
figure('Color','w','Units','inches','Position',[0 0 6.0 4.0]); hold on; grid on; box on;
yyaxis left; plot(confs, firing,'-o','LineWidth',1.8); ylabel('Firing rate (%)');
yyaxis right; plot(confs, rmse,'--s','LineWidth',1.8); ylabel('Tail RMSE (m)');
xlabel('Confidence level (1-\alpha)');
export_fig('figS1_alpha_scan');
end

function R8 = sweep_kNN(P, klist)
for i=1:numel(klist)
    P2=P; P2.kNN=klist(i);
    R = simulate_case(P2);
    R8(i).kNN=klist(i);
    R8(i).rmse=R.tail_q(1);
    R8(i).bits=R.bits_q/P2.T;
end
end

function plot_figS2_kNN(R8, klist)
rmse=[R8.rmse]; bits=[R8.bits];
figure('Color','w','Units','inches','Position',[0 0 6.0 4.0]); hold on; grid on; box on;
yyaxis left; plot(klist, rmse,'-o','LineWidth',1.8); ylabel('Tail RMSE (m)');
yyaxis right; plot(klist, bits,'--s','LineWidth',1.8); ylabel('Avg bits/step');
xlabel('kNN (CI neighbors)'); 
export_fig('figS2_kNN_sensitivity');
end

%% ===================== Plot helpers & math =====================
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

function [A,f] = f_cv(dt)
A=[1 dt 0 0; 0 1 0 0; 0 0 1 dt; 0 0 0 1]; f=@(x)A*x;
end
function [yi,h,H]=meas_rb(xtrue,xpred,sensorPos)
dx=xtrue(1)-sensorPos(1); dy=xtrue(3)-sensorPos(2);
r=sqrt(dx^2+dy^2); b=atan2(dy,dx); yi=[r;b];
dxp=xpred(1)-sensorPos(1); dyp=xpred(3)-sensorPos(2);
rp=sqrt(dxp^2+dyp^2)+1e-9;
h=@(x)[ sqrt((x(1)-sensorPos(1))^2 + (x(3)-sensorPos(2))^2);
        atan2(x(3)-sensorPos(2), x(1)-sensorPos(1)) ];
H=zeros(2,4);
H(1,1)=dxp/rp;      H(1,3)=dyp/rp;
H(2,1)=-dyp/(rp^2); H(2,3)= dxp/(rp^2);
end
function eps_t=midtread_quant(eps,Delta_vec,L)
if isscalar(Delta_vec), Delta_vec=[Delta_vec;Delta_vec]; end
D=Delta_vec(:); sat=L.*D; q=D.*round(eps./D);
q=max(min(q,sat),-sat); q(2)=wrapToPiLocal(q(2)); eps_t=q;
end
function [x,P]=mlq_update_approx(x,P,H,R,eps_tilde,g_sigma,Delta_vec)
if nargin<7, Delta_vec=[0;0]; end
if isscalar(Delta_vec), Delta_vec=[Delta_vec;Delta_vec]; end
SigmaQ_add=diag((Delta_vec(:).^2)/12);
S=H*P*H'+R+SigmaQ_add; K=(P*H')/S; G=g_sigma*randn(size(K)); Kt=K+G;
x=x+Kt*eps_tilde; I=eye(size(P));
P=(I-Kt*H)*P*(I-Kt*H)'+Kt*(R+SigmaQ_add)*Kt';
end
function [xf,Pf]=ci_fuse(x1,P1,x2,P2)
invP1=inv(P1); invP2=inv(P2); best=inf; wbest=0.5;
for w=0:0.01:1
    Pinv=w*invP1+(1-w)*invP2; J=-log(det(Pinv)+1e-12);
    if J<best, best=J; wbest=w; end
end
Pinv=wbest*invP1+(1-wbest)*invP2; Pf=inv(Pinv);
xf=Pf*(wbest*invP1*x1+(1-wbest)*invP2*x2);
end
function th=chi2_threshold(m,p)
f=@(t)gammainc(max(t,0)/2,m/2)-p;
guess=max(m+sqrt(2*m)*erfinv(2*p-1)*sqrt(2),1e-6);
th=fzero(f,guess);
if ~isfinite(th)||th<=0, if m==2&&abs(p-0.95)<1e-3, th=5.9915; else, th=m; end, end
end
function a=wrapToPiLocal(a), a=mod(a+pi,2*pi)-pi; end
function r=deg2radLocal(d), r=(pi/180)*d; end
