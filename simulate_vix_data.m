function [sim_data, X] = simulate_vix_data(true_params, num_years, Probs, z_pts)

eta_omega = true_params.eta_omega; epsilon_omega = true_params.epsilon_omega;
beta_omega = true_params.beta_omega; delta_omega = true_params.delta_omega;
eta_gamma = true_params.eta_gamma; epsilon_gamma = true_params.epsilon_gamma;
beta_gamma = true_params.beta_gamma; delta_gamma = true_params.delta_gamma;
nu = true_params.nu; k = true_params.k;
m_Q = true_params.m_Q; m_P = true_params.m_P;
sigma_futures = true_params.sigma_futures;
sigma_calls = true_params.sigma_calls;
sigma = true_params.sigma;

N_days = 252 * num_years + 1;
N_days = round(N_days);
dt = 1/252;

% % Simulate the State Process under P
X = zeros(N_days, 1);
X(1) = m_P;
exp_term = exp(-k * dt);
std_inc = sigma * sqrt((1 - exp(-2 * k * dt)) / (2 * k));
for i = 2:N_days
    mean_X = X(i-1) * exp_term + m_P * (1 - exp_term);
    X(i) = mean_X + std_inc * randn;
end

maturity_days = [10, 20, 30, 60, 90, 120, 150, 180, 210, 240, 270];
xi0_vals      = [0.0236, 0.0257, 0.0280, 0.0303, 0.0350, 0.0384, 0.0418, ...
                 0.0550, 0.0581,  0.0600, 0.0629];
rates         = [0.05, 0.0513, 0.0546, 0.0566, 0.0549, 0.0562, 0.0561, ...
                 0.0559, 0.056, 0.0562, 0.0552];
N_gauss_legendre = 20;

all_results = cell(N_days, numel(maturity_days));

for m = 1:numel(maturity_days)
    
    days_to_exp = maturity_days(m);
    T1 = days_to_exp/365;
    delta_vix = 30/365;
    T2 = T1 + delta_vix;
    xi0  = xi0_vals(m);
    rate = rates(m);

    omega = eta_omega * exp(-epsilon_omega * T1) + beta_omega * exp(-delta_omega * T1);
    gamma = eta_gamma * exp(-epsilon_gamma * T1) + beta_gamma * exp(-delta_gamma * T1);
    gamma = gamma / (1 + gamma);

    [T_nodes, w_nodes] = lgwt(N_gauss_legendre, T1, T2);
    Var_X_T1 = sigma^2 * (1 - exp(-2*k*T1)) / (2*k);
    std_X_T1 = sqrt(Var_X_T1);

    c_tT = exp(-k*(T_nodes - T1));
    h_tT = exp(-2*k*(T_nodes - T1)) * Var_X_T1;
    h_omega = -0.5 * omega^2 * h_tT;
    h_nu = -0.5 * nu^2 * h_tT;

    for i = 1:N_days
        X0 = X(i);
        mean_X_T1 = X0 * exp(-k*T1) + m_Q * (1 - exp(-k*T1));
        X_nodes = mean_X_T1 + std_X_T1 * z_pts;

        CX = c_tT * X_nodes';
        f_tT = (1 - gamma) * exp(omega * CX + h_omega) + gamma * exp(nu * CX + h_nu);
        V_integral = xi0 * (w_nodes.' * f_tT);
        VIX2_nodes = (10000 / delta_vix) * V_integral;
        VIX_nodes  = sqrt(max(VIX2_nodes, 0));

        Fut = sum(Probs .* VIX_nodes);

        m_low = 0.9; m_high = 2.0;

        Kmin = round(m_low  * Fut);
        Kmax = round(m_high * Fut);
        strikes = (Kmin:Kmax).';
        S = numel(strikes);
        
        if S > 0
            payoff_tT = max(bsxfun(@minus, VIX_nodes, strikes), 0);
            call_prices = exp(-rate * T1) * (payoff_tT * Probs.');
            
            Vols  = zeros(S,1);
            Vegas = zeros(S,1);
            for kIdx = 1:S
                K = strikes(kIdx);
                Vol = blkimpv(Fut, K, rate, T1, call_prices(kIdx));
                if isnan(Vol) || isinf(Vol) || Vol <= 0, Vol = 1e-4; end
                Vols(kIdx) = Vol;

                vega_k = blsvega(Fut, K, rate, T1, Vol, rate);
                if ~isfinite(vega_k) || vega_k <= 0, vega_k = eps; end
                Vegas(kIdx) = vega_k;
            end
            scaled_call_prices = call_prices ./ Vegas;
        else
            call_prices = []; Vols = []; Vegas = []; scaled_call_prices = [];
        end

        subtab = table(repmat(i, S, 1), repmat(days_to_exp, S, 1), strikes, ...
            call_prices, repmat(rate, S, 1), repmat(Fut, S, 1), Vols, Vegas, ...
            scaled_call_prices, 'VariableNames', {'sim_day','days','strike', ...
            'price','rate','futures','imp_vols','vegas','scaled_prices'});
        all_results{i, m} = subtab;
    end
end

simulated_data_one_factor = cell2table(all_results, ...
    'RowNames', strcat("day", string(1:N_days)), ...
    'VariableNames', strcat("maturity", string(1:numel(maturity_days))));

z_timeseries = cell(N_days, 1);
vegas_timeseries = cell(N_days, 1);

for row = 1:N_days
    daily_futures = zeros(numel(maturity_days), 1);
    daily_calls = cell(numel(maturity_days), 1);
    daily_vegas = cell(numel(maturity_days), 1);

    for col = 1:numel(maturity_days)
        sub_table = simulated_data_one_factor{row, col}{1};
        daily_futures(col) = log(max(sub_table.futures(1), 1e-6));
        daily_calls{col} = sub_table.scaled_prices;
        daily_vegas{col} = sub_table.vegas;
    end

    daily_calls = cell2mat(daily_calls);
    z_futures = daily_futures + sigma_futures * randn(size(daily_futures));
    z_calls = daily_calls + sigma_calls * randn(size(daily_calls));
    z_timeseries{row} = [z_futures; z_calls];
    vegas_timeseries{row} = cell2mat(daily_vegas);
end

sim_data.simulated_data_table = simulated_data_one_factor;
sim_data.z_timeseries = z_timeseries;
sim_data.vegas_timeseries = vegas_timeseries;
sim_data.maturity_days = maturity_days;
sim_data.xi0_vals = xi0_vals;
sim_data.rates = rates;
sim_data.N_gauss_legendre = N_gauss_legendre;
sim_data.dt = dt;
sim_data.total_obs = sum(cellfun(@numel, z_timeseries(2:end)));
end


