function main_uav_compare()
% Centralized EKF vs Event-trigger (no quant) vs Quantized-event (ours)
% —— 优化版：已修复集中式方位角wrap、集成稳定性修正与推荐参数 ——
rng(1);

% =================== Common config ===================
N        = 8;           % #UAVs (sensors)
T        = 600;         % steps
dt       = 0.1;
[A,f]    = f_cv(dt);

% Process/measurement
Q        = diag([0.02 0.2 0.02 0.2]);
R        = diag([3.0^2, (deg2radLocal(2.0))^2]);       % realistic noise
x0       = [0;1; 0;0.5];
P0       = 10*eye(4);

% Geometry (improves conditioning)
Rring    = 100;  w=0.02; 
phi      = linspace(0,2*pi,N+1); phi(end)=[];
uavPos   = @(k) [Rring*cos(w*k*dt+phi); Rring*sin(w*k*dt+phi)];  % 2xN

% Network & trigger parameters (stability-friendly)
alpha    = 0.15;                        % NIS 85% conf => more transmissions
theta    = chi2_threshold(2, 1-alpha);
rho      = 0.9;                         % link success prob
g_sigma  = 0.005;                       % smaller gain perturbation
M        = 80;                          % warm-start steps (no quantization)
use_CI   = true; 
kNN      = 3;                           % CI neighbors: ±1, ±2, ±3

% Quantization (ours)
L                = 9;                   % (2L+1) levels
DeltaBaseScale   = 0.25;                % adaptive step coeff (finer)

% Cholesky
cholQ    = chol(Q,'lower'); 
cholR    = chol(R,'lower');

% ---------- Pre-run truth ----------
x_true   = zeros(4,T);
x_true(:,1) = x0;
for k=2:T
    x_true(:,k) = f(x_true(:,k-1)) + cholQ*randn(4,1);
end
% precompute sensor positions
pos_all = zeros(2,N,T);
for k=1:T, pos_all(:,:,k) = uavPos(k); end

% =================== A: Centralized EKF (full precision) ===================
x_c = x0; P_c = P0;
rmse_c = zeros(T,1);
for k=1:T
    % Predict
    x_c = A*x_c; 
    P_c = A*P_c*A' + Q;

    % Stack all measurements
    H_stack = []; y_stack = []; h_stack = [];
    for i=1:N
        [yi, hfun, H_i] = meas_rb(x_true(:,k), x_c, pos_all(:,i,k));
        yi = yi + cholR*randn(2,1);     % add meas noise
        H_stack = [H_stack; H_i]; %#ok<AGROW>
        y_stack = [y_stack; yi]; %#ok<AGROW>
        h_stack = [h_stack; hfun(x_c)]; %#ok<AGROW>
    end
    eps_c = y_stack - h_stack;
    % ===== wrap bearing residuals for each sensor (fix spike) =====
    for idx = 2:2:(2*N)
        eps_c(idx) = mod(eps_c(idx) + pi, 2*pi) - pi;
    end

    S_c   = H_stack*P_c*H_stack' + kron(eye(N),R);
    K_c   = (P_c*H_stack')/S_c;
    x_c   = x_c + K_c*eps_c;
    I     = eye(size(P_c));
    P_c   = (I - K_c*H_stack)*P_c*(I - K_c*H_stack)' + K_c*kron(eye(N),R)*K_c';

    err = x_c - x_true(:,k);
    rmse_c(k) = norm(err([1,3]));
end

% =================== B: Event-trigger (no quantization) ===================
[~, ~, rmse_e, fire_e, bits_e] = distributed_run(false);

% =================== C: Quantized-event (ours) ===================
[~, ~, rmse_q, fire_q, bits_q] = distributed_run(true);

% =================== Plot ===================
smo = 5;  % moving average window for nicer display
figure('Color','w','Units','inches','Position',[0 0 6.8 4.6]);
hold on;
plot(movmean(rmse_c,smo),'LineWidth',2);             % centralized
plot(movmean(rmse_e,smo),'LineWidth',2);             % event-trigger no quant
plot(movmean(rmse_q,smo),'LineWidth',2);             % quantized-event
grid on; box on;
xlabel('Time step, k');
ylabel('RMSE over agents / centralized (m)');
title('Centralized vs Event-trigger (no quant) vs Quantized-event');
legend({'Centralized EKF (full precision)',...
        'Event-trigger (no quantization)',...
        'Quantized-event (ours)'}, 'Location','northwest');
try
    exportgraphics(gcf,'rmse_compare.png','Resolution',600);
    exportgraphics(gcf,'rmse_compare.pdf','ContentType','vector');
catch
    saveas(gcf,'rmse_compare.png');
    saveas(gcf,'rmse_compare.pdf');
end

% =================== Print metrics ===================
tail = (T-99):T;  % last 100 steps
mm = @(z) mean(z(tail)); ss = @(z) std(z(tail));
fprintf('\n==== Metrics (over %d steps, %d agents) ====\n', T, N);
fprintf('Centralized:  tail RMSE mean±std = %.2f±%.2f m | triggers=100%% | bits/step≈%.1f\n', ...
        mm(rmse_c), ss(rmse_c), 2*32*N);
fprintf('Event-trigger (no quant): firing=%.2f%% | bits/step≈%.1f | tail=%.2f±%.2f m\n', ...
        100*fire_e/(T*N), bits_e/T, mm(rmse_e), ss(rmse_e));
fprintf('Quantized-event:         firing=%.2f%% | bits/step≈%.1f | tail=%.2f±%.2f m\n\n', ...
        100*fire_q/(T*N), bits_q/T, mm(rmse_q), ss(rmse_q));

% =================== Nested: distributed runner ===================
    function [xhat, P, rmse, fires, bits_sent] = distributed_run(use_quant)
        xhat  = repmat(x0,1,N) + 0.5*randn(4,N);
        P     = repmat(P0,1,1,N);
        rmse  = zeros(T,1);
        fires = 0; bits_sent = 0;

        for k=1:T
            pos = pos_all(:,:,k);

            % Prediction
            for i=1:N
                xhat(:,i)   = A*xhat(:,i);
                P(:,:,i)    = A*P(:,:,i)*A' + Q;
            end

            % Local measure/trigger/update/broadcast
            inbox = cell(1,N);
            for i=1:N
                % measurement with noise
                [yi, hfun, H] = meas_rb(x_true(:,k), xhat(:,i), pos(:,i));
                yi    = yi + cholR*randn(2,1);
                ypred = hfun(xhat(:,i));
                eps_i = yi - ypred;
                eps_i(2) = wrapToPiLocal(eps_i(2));
                S_i   = H*P(:,:,i)*H' + R;
                nis   = eps_i' * (S_i \ eps_i);

                send_now = (k<=M) || (nis>theta);
                if send_now
                    fires = fires + 1;

                    if use_quant
                        if k<=M
                            eps_tilde = eps_i;            % warm-start: no quant
                            Dv        = [0;0];
                        else
                            Dv        = DeltaBaseScale * sqrt(max(diag(S_i),1e-12)); % Δ
                            eps_tilde = midtread_quant(eps_i, Dv, L);
                        end
                        [xhat(:,i), P(:,:,i)] = mlq_update_approx(...
                            xhat(:,i), P(:,:,i), H, R, eps_tilde, g_sigma, Dv);
                        % bits
                        if k<=M
                            bits_sent = bits_sent + 2*32; % warm-start counted as full-precision
                        else
                            bits_sent = bits_sent + 2*ceil(log2(2*L+1));
                        end
                    else
                        % event-trigger but no quantization: full precision
                        eps_tilde = eps_i;
                        Dv        = [0;0];               % Δ=0
                        [xhat(:,i), P(:,:,i)] = mlq_update_approx(...
                            xhat(:,i), P(:,:,i), H, R, eps_tilde, g_sigma, Dv);
                        bits_sent = bits_sent + 2*32;
                    end

                    % Broadcast to neighbors with drops (unify Dv)
                    for j=1:N
                        if j==i, continue; end
                        if rand < rho
                            inbox{j}{end+1} = struct('H',H,'eps',eps_tilde,'Delta',Dv);
                        end
                    end
                end
            end

            % Reception and sequential update
            for j=1:N
                pkts = inbox{j};
                if isempty(pkts), continue; end
                for p=1:numel(pkts)
                    H  = pkts{p}.H;
                    ep = pkts{p}.eps;
                    Dv = pkts{p}.Delta;     % 2x1 double
                    [xhat(:,j), P(:,:,j)] = mlq_update_approx(...
                         xhat(:,j), P(:,:,j), H, R, ep, g_sigma, Dv);
                end
            end

            % CI fusion among ±1, ±2, ±3 neighbors
            if use_CI
                for j=1:N
                    idx = unique(mod((j-1)+(-kNN:kNN), N)+1); 
                    idx(idx==j)=[];
                    for ni = idx
                        [xhat(:,j), P(:,:,j)] = ci_fuse(xhat(:,j), P(:,:,j), xhat(:,ni), P(:,:,ni));
                    end
                end
            end

            % Metrics: RMSE averaged over agents (pos x,y)
            err = xhat - x_true(:,k);
            rmse(k) = sqrt(mean(sum(reshape(err([1,3],:),2,[]).^2,1)));
        end
    end

% =================== Helpers ===================
function [A,f] = f_cv(dt)
    A = [1 dt 0  0;
         0  1 0  0;
         0  0 1 dt;
         0  0 0  1];
    f = @(x) A*x;
end

function [yi,h,H] = meas_rb(xtrue, xpred, sensorPos)
    % noiseless measurement (noise added by caller)
    dx = xtrue(1) - sensorPos(1); 
    dy = xtrue(3) - sensorPos(2);
    r  = sqrt(dx^2 + dy^2);
    b  = atan2(dy,dx);
    yi = [r; b];

    % linearization at xpred
    dxp = xpred(1) - sensorPos(1); 
    dyp = xpred(3) - sensorPos(2);
    rp  = sqrt(dxp^2 + dyp^2) + 1e-9;

    h = @(x)[ sqrt((x(1)-sensorPos(1))^2 + (x(3)-sensorPos(2))^2);
              atan2(x(3)-sensorPos(2), x(1)-sensorPos(1)) ];

    H = zeros(2,4);
    H(1,1) = dxp/rp;        H(1,3) = dyp/rp;
    H(2,1) = -dyp/(rp^2);   H(2,3) =  dxp/(rp^2);
end

function eps_t = midtread_quant(eps, Delta_vec, L)
    if isscalar(Delta_vec), Delta_vec = [Delta_vec; Delta_vec]; end
    D   = Delta_vec(:);
    sat = L.*D;
    q   = D .* round(eps ./ D);
    q   = max(min(q, sat), -sat);
    q(2)= wrapToPiLocal(q(2));
    eps_t = q;
end

function [x,P] = mlq_update_approx(x,P,H,R,eps_tilde,g_sigma,Delta_vec)
    if nargin<7, Delta_vec=[0;0]; end
    if isscalar(Delta_vec), Delta_vec=[Delta_vec; Delta_vec]; end
    SigmaQ_add = diag((Delta_vec(:).^2)/12);   % correct quantization noise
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
    for w=0:0.01:1     % finer line search
        Pinv = w*invP1 + (1-w)*invP2;
        J    = -log(det(Pinv)+1e-12);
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

end
