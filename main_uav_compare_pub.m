function main_uav_compare_pub_dual()
% === RMSE vs. time (publication-ready, color + black&white) =============
% Centralized EKF  vs  Event-trigger (no quant)  vs  Quantized-event (ours)
% - Color figure: no in-figure title (caption handles the title in paper)
% - B/W figure: distinct line styles for print-friendly grayscale
rng(1);

%% ---------------- Common config ----------------
N  = 8;   T = 600;   dt = 0.1;
[A,f] = f_cv(dt);

% Process / measurement
Q  = diag([0.02 0.2 0.02 0.2]);
R  = diag([3.0^2, (deg2radLocal(2.0))^2]);
x0 = [0;1; 0;0.5];
P0 = 10*eye(4);

% Geometry (better conditioning)
Rring = 100;  w = 0.02;
phi    = linspace(0,2*pi,N+1); phi(end)=[];
uavPos = @(k) [Rring*cos(w*k*dt+phi); Rring*sin(w*k*dt+phi)]; % 2xN

% Event-trigger / network (stable defaults)
alpha   = 0.15;                   % NIS confidence 85%
theta   = chi2_threshold(2, 1-alpha);
rho     = 0.9;                    % link success probability
g_sigma = 0.005;                  % gain perturbation scale
M       = 80;                     % warm-start (no quantization)
use_CI  = true;
kNN     = 3;                      % CI neighbors: ±1, ±2, ±3

% Quantization (ours)
L               = 9;              % (2L+1) levels
DeltaBaseScale  = 0.25;           % adaptive step ~ 0.25*sqrt(var)

% Plot style
fontName = 'Times New Roman';  fs_ax = 11;  fs_lbl = 12;  fs_leg = 10;
smo = 7;                        % smoothing for display only

% Cholesky
cholQ = chol(Q,'lower');  cholR = chol(R,'lower');

%% ---------------- Ground truth & positions ----------------
x_true = zeros(4,T); x_true(:,1) = x0;
for k=2:T, x_true(:,k) = f(x_true(:,k-1)) + cholQ*randn(4,1); end
pos_all = zeros(2,N,T);  for k=1:T, pos_all(:,:,k) = uavPos(k); end

%% ---------------- A) Centralized EKF (full precision) ----------------
x_c = x0;  P_c = P0;  rmse_c = zeros(T,1);
for k=1:T
    x_c = A*x_c;  P_c = A*P_c*A' + Q;

    Hs = []; ys = []; hs = [];
    for i=1:N
        [yi, hfun, Hi] = meas_rb(x_true(:,k), x_c, pos_all(:,i,k));
        yi = yi + cholR*randn(2,1);
        Hs = [Hs; Hi]; ys = [ys; yi]; hs = [hs; hfun(x_c)];
    end
    eps_c = ys - hs;
    % wrap bearing residuals (every 2nd element)
    for idx=2:2:(2*N), eps_c(idx) = mod(eps_c(idx)+pi, 2*pi) - pi; end

    S = Hs*P_c*Hs' + kron(eye(N), R);
    K = (P_c*Hs')/S;
    x_c = x_c + K*eps_c;
    I = eye(size(P_c));
    P_c = (I-K*Hs)*P_c*(I-K*Hs)' + K*kron(eye(N),R)*K';

    e = x_c - x_true(:,k);
    rmse_c(k) = norm(e([1,3]));
end

%% ---------------- B) Event-trigger (no quantization) ----------------
[~, ~, rmse_e, fire_e, bits_e] = distributed_run(false);

%% ---------------- C) Quantized-event (ours) ----------------
[~, ~, rmse_q, fire_q, bits_q] = distributed_run(true);

%% ---------------- Metrics (print to console for caption/table) --------
tail = (T-99):T;  m=@(z)mean(z(tail));  s=@(z)std(z(tail));
fprintf('\n==== Metrics (over %d steps, %d agents) ====\n', T, N);
fprintf('Centralized:  tail RMSE = %.2f±%.2f m | triggers=100%% | bits/step≈%.1f\n', ...
        m(rmse_c), s(rmse_c), 2*32*N);
fprintf('Event (noq):  firing=%.2f%% | bits/step≈%.1f | tail=%.2f±%.2f m\n', ...
        100*fire_e/(T*N), bits_e/T, m(rmse_e), s(rmse_e));
fprintf('Quant (ours): firing=%.2f%% | bits/step≈%.1f | tail=%.2f±%.2f m\n', ...
        100*fire_q/(T*N), bits_q/T, m(rmse_q), s(rmse_q));

%% ---------------- Prepare smoothed curves & axis limits ---------------
c_sm = movmean(rmse_c, smo);
e_sm = movmean(rmse_e, smo);
q_sm = movmean(rmse_q, smo);
yMax = ceil((max([c_sm(:); e_sm(:); q_sm(:)])*1.05)/0.5)*0.5; % 0.5 step ticks

%% ---------------- Figure 1: COLOR (no in-figure title) ----------------
figure('Color','w','Units','inches','Position',[0 0 6.0 4.0]); % single-column
hold on;
p1 = plot(c_sm, 'LineWidth', 2);
p2 = plot(e_sm, 'LineWidth', 2);
p3 = plot(q_sm, 'LineWidth', 2);
grid on; box on;

set(gca,'FontName',fontName,'FontSize',fs_ax,'LineWidth',1, ...
        'XLim',[1 T], 'XTick',0:100:T, ...
        'YLim',[0 yMax], 'YTick',0:0.5:yMax);

xlabel('Time step, k','FontName',fontName,'FontSize',fs_lbl);
ylabel('RMSE over agents (m)','FontName',fontName,'FontSize',fs_lbl);
% no title (caption will serve as title in manuscript)

lg = legend([p1 p2 p3], ...
    {'Centralized EKF (full precision)', ...
     'Event-trigger (no quantization)', ...
     'Quantized-event (ours)'}, ...
    'Location','northwest','Box','on','FontName',fontName,'FontSize',fs_leg);

% Export color
try
    exportgraphics(gcf,'fig1_rmse_compare_color.png','Resolution',600);
    exportgraphics(gcf,'fig1_rmse_compare_color.pdf','ContentType','vector');
    exportgraphics(gcf,'fig1_rmse_compare_color.eps','ContentType','vector');
catch
    saveas(gcf,'fig1_rmse_compare_color.png');
    saveas(gcf,'fig1_rmse_compare_color.pdf');
    saveas(gcf,'fig1_rmse_compare_color.eps','epsc');
end

%% ---------------- Figure 2: BLACK & WHITE (linestyles) ----------------
figure('Color','w','Units','inches','Position',[0 0 6.0 4.0]); % single-column
hold on;
p1 = plot(c_sm, 'k-', 'LineWidth', 2);    % Centralized: solid
p2 = plot(e_sm, 'k--','LineWidth', 2);    % Event: dashed
p3 = plot(q_sm, 'k:', 'LineWidth', 2);    % Quantized: dotted
grid on; box on;

set(gca,'FontName',fontName,'FontSize',fs_ax,'LineWidth',1, ...
        'XLim',[1 T], 'XTick',0:100:T, ...
        'YLim',[0 yMax], 'YTick',0:0.5:yMax);

xlabel('Time step, k','FontName',fontName,'FontSize',fs_lbl);
ylabel('RMSE over agents (m)','FontName',fontName,'FontSize',fs_lbl);
% no title (caption will serve as title)

lg = legend([p1 p2 p3], ...
    {'Centralized EKF (full precision)', ...
     'Event-trigger (no quantization)', ...
     'Quantized-event (ours)'}, ...
    'Location','northeast','Box','on','FontName',fontName,'FontSize',fs_leg);

% Export black & white
try
    exportgraphics(gcf,'fig1_rmse_compare_bw.png','Resolution',600);
    exportgraphics(gcf,'fig1_rmse_compare_bw.pdf','ContentType','vector');
    exportgraphics(gcf,'fig1_rmse_compare_bw.eps','ContentType','vector');
catch
    saveas(gcf,'fig1_rmse_compare_bw.png');
    saveas(gcf,'fig1_rmse_compare_bw.pdf');
    saveas(gcf,'fig1_rmse_compare_bw.eps','epsc');
end

disp('Saved figures: fig1_rmse_compare_color.* and fig1_rmse_compare_bw.*');

%% ================== Nested: distributed runner ==================
    function [xhat, P, rmse, fires, bits_sent] = distributed_run(use_quant)
        xhat = repmat(x0,1,N) + 0.5*randn(4,N);
        P    = repmat(P0,1,1,N);
        rmse = zeros(T,1); fires = 0; bits_sent = 0;

        for k=1:T
            pos = pos_all(:,:,k);

            % Prediction
            for i=1:N
                xhat(:,i) = A*xhat(:,i);
                P(:,:,i)  = A*P(:,:,i)*A' + Q;
            end

            % Local measurement, trigger, update, broadcast
            inbox = cell(1,N);
            for i=1:N
                [yi, hfun, H] = meas_rb(x_true(:,k), xhat(:,i), pos(:,i));
                yi = yi + cholR*randn(2,1);
                ypred = hfun(xhat(:,i));
                eps_i = yi - ypred;  eps_i(2) = wrapToPiLocal(eps_i(2));
                S_i = H*P(:,:,i)*H' + R;
                nis = eps_i' * (S_i \ eps_i);

                send_now = (k<=M) || (nis>theta);
                if send_now
                    fires = fires + 1;

                    if use_quant
                        if k<=M
                            eps_tilde = eps_i;   Dv = [0;0];
                            bits_sent = bits_sent + 2*32; % warm-start counted as full-precision
                        else
                            Dv = DeltaBaseScale * sqrt(max(diag(S_i),1e-12));
                            eps_tilde = midtread_quant(eps_i, Dv, L);
                            bits_sent = bits_sent + 2*ceil(log2(2*L+1));
                        end
                    else
                        eps_tilde = eps_i;  Dv = [0;0];
                        bits_sent = bits_sent + 2*32;
                    end

                    [xhat(:,i), P(:,:,i)] = mlq_update_approx( ...
                        xhat(:,i), P(:,:,i), H, R, eps_tilde, g_sigma, Dv);

                    % broadcast with drops
                    for j=1:N
                        if j==i, continue; end
                        if rand < rho
                            inbox{j}{end+1} = struct('H',H,'eps',eps_tilde,'Delta',Dv);
                        end
                    end
                end
            end

            % Receive & sequential updates
            for j=1:N
                pkts = inbox{j}; if isempty(pkts), continue; end
                for p=1:numel(pkts)
                    H  = pkts{p}.H;  ep = pkts{p}.eps;  Dv = pkts{p}.Delta;
                    [xhat(:,j), P(:,:,j)] = mlq_update_approx( ...
                        xhat(:,j), P(:,:,j), H, R, ep, g_sigma, Dv);
                end
            end

            % CI fusion
            if use_CI
                for j=1:N
                    idx = unique(mod((j-1)+(-kNN:kNN), N)+1);  idx(idx==j)=[];
                    for ni = idx
                        [xhat(:,j), P(:,:,j)] = ci_fuse(xhat(:,j), P(:,:,j), xhat(:,ni), P(:,:,ni));
                    end
                end
            end

            e = xhat - x_true(:,k);
            rmse(k) = sqrt(mean(sum(reshape(e([1,3],:),2,[]).^2,1)));
        end
    end

%% ================== Helpers ==================
function [A,f] = f_cv(dt)
    A = [1 dt 0  0;
         0  1 0  0;
         0  0 1 dt;
         0  0 0  1];
    f = @(x) A*x;
end

function [yi,h,H] = meas_rb(xtrue, xpred, sensorPos)
    % noiseless measurement (noise added by caller)
    dx = xtrue(1) - sensorPos(1);  dy = xtrue(3) - sensorPos(2);
    r  = sqrt(dx^2 + dy^2);        b  = atan2(dy,dx);
    yi = [r; b];

    % linearization at xpred
    dxp = xpred(1) - sensorPos(1); dyp = xpred(3) - sensorPos(2);
    rp  = sqrt(dxp^2 + dyp^2) + 1e-9;
    h = @(x)[ sqrt((x(1)-sensorPos(1))^2 + (x(3)-sensorPos(2))^2);
              atan2(x(3)-sensorPos(2), x(1)-sensorPos(1)) ];
    H = zeros(2,4);
    H(1,1) = dxp/rp;        H(1,3) = dyp/rp;
    H(2,1) = -dyp/(rp^2);   H(2,3) =  dxp/(rp^2);
end

function eps_t = midtread_quant(eps, Delta_vec, L)
    if isscalar(Delta_vec), Delta_vec = [Delta_vec; Delta_vec]; end
    D = Delta_vec(:);  sat = L.*D;
    q = D .* round(eps ./ D);
    q = max(min(q, sat), -sat);
    q(2) = wrapToPiLocal(q(2));
    eps_t = q;
end

function [x,P] = mlq_update_approx(x,P,H,R,eps_tilde,g_sigma,Delta_vec)
    if nargin<7, Delta_vec=[0;0]; end
    if isscalar(Delta_vec), Delta_vec=[Delta_vec; Delta_vec]; end
    SigmaQ_add = diag((Delta_vec(:).^2)/12);
    S  = H*P*H' + R + SigmaQ_add;
    K  = (P*H')/S;
    G  = g_sigma * randn(size(K));        % robust gain perturbation
    Kt = K + G;
    x  = x + Kt*eps_tilde;
    I  = eye(size(P));
    P  = (I - Kt*H)*P*(I - Kt*H)' + Kt*(R+SigmaQ_add)*Kt';  % Joseph form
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
function r = deg2radLocal(d), r = (pi/180) * d; end

end
