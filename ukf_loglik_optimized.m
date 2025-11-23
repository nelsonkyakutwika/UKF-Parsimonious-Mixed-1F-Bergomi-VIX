function [negLogL, X_updated] = ukf_loglik_optimized(params, ...
    sim_data, Probs, z_pts, k, m_Q, m_P)

eta_omega = params(1); epsilon_omega = params(2); beta_omega = params(3);
delta_omega = params(4); eta_gamma = params(5); epsilon_gamma = params(6);
beta_gamma = params(7); delta_gamma = params(8); nu = params(9);
sigma_futures = params(10); sigma_calls = params(11);

z_timeseries = sim_data.z_timeseries;
vegas_timeseries = sim_data.vegas_timeseries;
maturity_days = sim_data.maturity_days;
xi0_vals = sim_data.xi0_vals;
rates = sim_data.rates;
N_gauss_legendre = sim_data.N_gauss_legendre;
dt = sim_data.dt;
simulated_data_table = sim_data.simulated_data_table;

N_days = numel(z_timeseries);
N_maturities = numel(maturity_days);

maturity_details = cell(1, N_maturities);
for m = 1:N_maturities
    T1 = maturity_days(m)/365;
    delta_vix = 30/365;
    T2 = T1 + delta_vix;

    s = struct();
    s.T1 = T1; s.rate = rates(m); s.xi0 = xi0_vals(m); s.delta_vix = delta_vix;
    s.omega = eta_omega * exp(-epsilon_omega * T1) + beta_omega * exp(-delta_omega * T1);
    gamma_val = eta_gamma * exp(-epsilon_gamma * T1) + beta_gamma * exp(-delta_gamma * T1);
    s.gamma = gamma_val / (1 + gamma_val);

    [T_nodes, w_nodes] = lgwt(N_gauss_legendre, T1, T2);
    s.w_nodes = w_nodes;
    
    sigma_sq = 1.0; 
    Var_X_T1 = sigma_sq * (1 - exp(-2*k*T1)) / (2*k);
    s.std_X_T1 = sqrt(Var_X_T1);

    s.c_tT = exp(-k*(T_nodes - T1));
    h_tT = exp(-2*k*(T_nodes - T1)) * Var_X_T1;
    s.h_omega = -0.5 * s.omega^2 * h_tT;
    s.h_nu = -0.5 * nu^2 * h_tT;
    
    maturity_details{m} = s;
end

alpha = 1.0;  beta = 2; L = 1; kappa = 0;
negLogL = 0.0;

exp_ou = exp(-k*dt);
Qproc = (1 - exp(-2*k*dt)) / (2*k);

X_updated = zeros(N_days, 1);
X_updated(1) = m_P;
P_updated = zeros(N_days, 1);
P_updated(1) = 1e-4;

for n = 2:N_days
    
    % Prediction step
    X_predicted = exp_ou*X_updated(n-1) + m_P *(1-exp_ou);
    P_predicted = exp_ou^2 * P_updated(n-1) + Qproc;

    % Sigma points
    lambda = alpha^2*(L + kappa) - L;
    spread = L + lambda;
    P_pred_sqrt = sqrt(max(P_predicted, 0));
    Xi_n = [X_predicted, X_predicted + sqrt(spread)*P_pred_sqrt,...
        X_predicted - sqrt(spread)*P_pred_sqrt];

    % Weights
    W0_m = lambda/spread;  W0_c = W0_m + (1 - alpha^2 + beta);
    W1_m = 1/(2*spread);
    weights_m = [W0_m, W1_m, W1_m];
    weights_c = [W0_c, W1_m, W1_m];

    z = z_timeseries{n};
    num_sigma_points = 2*L + 1;
    numFut = N_maturities;
    num_measurements = numel(z);
    numCalls = num_measurements - numFut;

    Z_sigma_points_futures = zeros(numFut, num_sigma_points);
    Z_sigma_points_calls = zeros(numCalls, num_sigma_points);
    call_row_start = 1;

    for m = 1:N_maturities
        md = maturity_details{m};
        mu_T1 = Xi_n*exp(-k*md.T1) + m_Q*(1 - exp(-k*md.T1));

        VIX_nodes_MS = compute_vix_nodes_all_sigmas(mu_T1, md.std_X_T1, ...
            md.c_tT, md.h_omega, md.h_nu, md.w_nodes, md.xi0, md.omega,...
            nu, md.gamma, md.delta_vix, z_pts);

        fut_sigma = Probs * VIX_nodes_MS;
        Z_sigma_points_futures(m, :) = fut_sigma;

        sub_table = simulated_data_table{n, m}{1};
        strikes = sub_table.strike(:);
        nK = numel(strikes);
        
        if nK > 0
            for k_idx = 1:nK
                K = strikes(k_idx);
                % quant (M) and sigma (S) points
                payoff_MS_k = max(VIX_nodes_MS - K, 0); %  M x S
                call_price_S = exp(-md.rate*md.T1) * (Probs * payoff_MS_k); % 1 x S
                Z_sigma_points_calls(call_row_start + k_idx - 1, :) = call_price_S;
            end
            call_row_start = call_row_start + nK;
        end
    end

    Z_sigma_points_futures = log(max(Z_sigma_points_futures, 1e-6));
    vegas = vegas_timeseries{n};
    if ~isempty(vegas) && numCalls > 0
        Z_sigma_points_calls = Z_sigma_points_calls ./ vegas;
    end
    
    Z_sigma_points = [Z_sigma_points_futures; Z_sigma_points_calls];
    z_predicted = Z_sigma_points * weights_m.';
    
    innov = z - z_predicted;
    D = Z_sigma_points - z_predicted;
    
    R_diag = [repmat(sigma_futures^2, numFut, 1); repmat(sigma_calls^2, numCalls, 1)];
    R_matrix = diag(R_diag);

    S = (D .* weights_c) * D.' + R_matrix;
    S = (S + S.')/2; % Ensure symmetry

    jitter = 1e-8;
    max_tries = 5;
    [U, pd] = chol(S, 'upper');
    
    while pd ~= 0 && max_tries > 0
        S = S + jitter * eye(size(S,1));
        [U, pd] = chol(S, 'upper');
        jitter = jitter * 10; 
        max_tries = max_tries - 1;
    end

    if pd ~= 0
        negLogL = 1e10; 
        return;
    end

    dx = (Xi_n - X_predicted);
    C  = (dx .* weights_c) * D.';
    
    K_gain = C / S;
    X_updated(n) = X_predicted + K_gain * innov;
    P_updated(n) = P_predicted - K_gain * S * K_gain';
    
    logdetS = 2 * sum(log(diag(U)));
    maha_dist = innov' * (S \ innov);
    
    nll_day = 0.5 * (logdetS + maha_dist + num_measurements*log(2*pi));
    negLogL = negLogL + nll_day;
end

end