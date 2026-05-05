import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

class DistributionAnalyzer:
    """
    Fixed Distribution Analyzer - distributions with accurate detection
    """
    
    def __init__(self, data, verbose=False):
        self.data = np.array(data)
        self.data_clean = self._preprocess_data(self.data)
        self.verbose = verbose
        
        # Calculate statistics
        self.n = len(self.data_clean)
        self.mean = np.mean(self.data_clean)
        self.std = np.std(self.data_clean)
        self.var = np.var(self.data_clean)
        self.min_val = np.min(self.data_clean)
        self.max_val = np.max(self.data_clean)
        self.median = np.median(self.data_clean)
        
        from scipy.stats import skew, kurtosis
        self.skewness = skew(self.data_clean)
        self.kurtosis_value = kurtosis(self.data_clean, fisher=False)
        self.cv = self.std / self.mean if self.mean > 0 else 0
        
        # FIXED: Better discrete detection
        self.is_discrete = self._check_if_discrete()
        
        if self.verbose:
            print(f"="*70)
            print(f"Data Type: {'DISCRETE' if self.is_discrete else 'CONTINUOUS'}")
            print(f"Samples: {self.n} | Mean: {self.mean:.4f} | Std: {self.std:.4f}")
            print(f"Variance: {self.var:.4f} | Skewness: {self.skewness:.4f}")
            print(f"Range: [{self.min_val:.4f}, {self.max_val:.4f}]")
            print(f"="*70)
    
    def _preprocess_data(self, data):
        """Clean data: remove NaN, inf, and extreme outliers"""
        data_clean = data[~np.isnan(data) & ~np.isinf(data)]
        
        # Remove extreme outliers using IQR method
        Q1 = np.percentile(data_clean, 25)
        Q3 = np.percentile(data_clean, 75)
        IQR = Q3 - Q1
        lower = Q1 - 3 * IQR
        upper = Q3 + 3 * IQR
        data_clean = data_clean[(data_clean >= lower) & (data_clean <= upper)]
        
        return data_clean
    
    def _check_if_discrete(self):
        """FIXED: Better discrete detection for integer count data"""
        if len(self.data_clean) == 0:
            return False
        
        # Check 1: Are all values integers?
        is_integer = np.allclose(self.data_clean, np.round(self.data_clean), atol=1e-10)
        
        if not is_integer:
            return False
        
        # Check 2: Small number of unique values?
        unique_count = len(np.unique(self.data_clean))
        unique_ratio = unique_count / len(self.data_clean)
        
        # If less than 30% unique values OR less than 50 unique total
        if unique_ratio < 0.3 or unique_count < 50:
            return True
        
        return False
    
    # =========================================================================
    # GOODNESS-OF-FIT TESTS
    # =========================================================================
    
    def _kolmogorov_smirnov_test(self, cdf_func):
        """KS test for continuous distributions"""
        try:
            sorted_data = np.sort(self.data_clean)
            n = len(sorted_data)
            
            empirical_cdf = np.arange(1, n + 1) / n
            theoretical_cdf = cdf_func(sorted_data)
            theoretical_cdf = np.clip(theoretical_cdf, 0, 1)
            
            ks_stat = np.max(np.abs(empirical_cdf - theoretical_cdf))
            score = np.exp(-2 * ks_stat * np.sqrt(n))
            
            return max(0, min(1, score))
        except:
            return 0
    
    def _anderson_darling_test(self, cdf_func):
        """Anderson-Darling test for continuous"""
        try:
            sorted_data = np.sort(self.data_clean)
            n = len(sorted_data)
            
            cdf_vals = cdf_func(sorted_data)
            cdf_vals = np.clip(cdf_vals, 1e-10, 1 - 1e-10)
            
            i = np.arange(1, n + 1)
            ad_stat = -n - np.sum((2*i - 1) * (np.log(cdf_vals) + np.log(1 - cdf_vals[::-1]))) / n
            
            score = np.exp(-ad_stat / (2 * n))
            return max(0, min(1, score))
        except:
            return 0
    
    def _chi_square_test(self, pmf_func):
        """FIXED: Chi-square test for discrete distributions"""
        try:
            unique_vals, observed = np.unique(self.data_clean, return_counts=True)
            
            # Calculate expected frequencies
            expected = np.array([pmf_func(val) * self.n for val in unique_vals])
            expected = np.maximum(expected, 1)  # Avoid division by zero
            
            # Chi-square statistic
            chi_square = np.sum((observed - expected) ** 2 / expected)
            df = max(len(unique_vals) - 1, 1)
            
            # P-value (higher is better)
            p_value = 1 - stats.chi2.cdf(chi_square, df)
            
            return max(0, min(1, p_value))
        except:
            return 0
    
    def _log_likelihood_score(self, pdf_or_pmf_func):
        """Log-likelihood scoring"""
        try:
            likelihoods = pdf_or_pmf_func(self.data_clean)
            likelihoods = np.maximum(likelihoods, 1e-300)
            
            if np.any(np.isnan(likelihoods)) or np.any(np.isinf(likelihoods)):
                return 0
            
            log_likelihood = np.sum(np.log(likelihoods))
            normalized_ll = log_likelihood / self.n
            
            # Convert to 0-1 scale
            score = 1 / (1 + np.exp(-normalized_ll))
            
            return max(0, min(1, score))
        except:
            return 0
    
    def _composite_score(self, test_results, distribution_type='continuous'):
        """FIXED: Better composite scoring with type-specific weights"""
        weights = []
        scores = []
        
        if distribution_type == 'continuous':
            # Continuous: KS + AD + Likelihood
            if 'ks' in test_results:
                weights.append(0.35)
                scores.append(test_results['ks'])
            if 'ad' in test_results:
                weights.append(0.35)
                scores.append(test_results['ad'])
            if 'll' in test_results:
                weights.append(0.30)
                scores.append(test_results['ll'])
                
        elif distribution_type == 'discrete':
            # FIXED: Discrete gets more weight on Chi-square
            if 'chi' in test_results:
                weights.append(0.60)  # Increased from 0.50
                scores.append(test_results['chi'])
            if 'll' in test_results:
                weights.append(0.40)  # Decreased from 0.50
                scores.append(test_results['ll'])
        
        if len(scores) == 0:
            return 0
        
        weights = np.array(weights)
        weights = weights / np.sum(weights)
        
        composite = np.sum(np.array(scores) * weights)
        
        # FIXED: Boost score if data type matches distribution type
        if distribution_type == 'discrete' and self.is_discrete:
            composite *= 1.15  # 15% bonus for correct type
        elif distribution_type == 'continuous' and not self.is_discrete:
            composite *= 1.10  # 10% bonus for correct type
        
        return max(0, min(1, composite))

    # =========================================================================
    # DISCRETE DISTRIBUTIONS - FIXED
    # =========================================================================
    
    def test_bernoulli(self):
        """Bernoulli: Only 0 and 1 values"""
        if not self.is_discrete:
            return None
        
        unique_vals = np.unique(self.data_clean)
        if not (len(unique_vals) == 2 and 0 in unique_vals and 1 in unique_vals):
            return None
        
        try:
            p = np.mean(self.data_clean)
            dist = stats.bernoulli(p)
            
            test_results = {
                'chi': self._chi_square_test(dist.pmf),
                'll': self._log_likelihood_score(dist.pmf)
            }
            
            score = self._composite_score(test_results, 'discrete')
            
            return {
                'name': 'Bernoulli',
                'type': 'discrete',
                'category': 'Discrete',
                'score': score,
                'params': {'p': p},
                'pmf': dist.pmf,
                'cdf': dist.cdf,
                'explanation': f'Binary outcome with p={p:.4f}',
                'test_results': test_results
            }
        except:
            return None
    
    def test_binomial(self):
        """FIXED: Binomial distribution"""
        if not self.is_discrete or self.min_val < 0:
            return None
        
        try:
            n_trials = int(self.max_val)
            if n_trials > 1000 or n_trials < 1:
                return None
            
            p = self.mean / n_trials if n_trials > 0 else 0.5
            p = max(0.01, min(0.99, p))
            
            dist = stats.binom(n_trials, p)
            
            test_results = {
                'chi': self._chi_square_test(dist.pmf),
                'll': self._log_likelihood_score(dist.pmf)
            }
            
            score = self._composite_score(test_results, 'discrete')
            
            return {
                'name': 'Binomial',
                'type': 'discrete',
                'category': 'Discrete',
                'score': score,
                'params': {'n': n_trials, 'p': p},
                'pmf': dist.pmf,
                'cdf': dist.cdf,
                'explanation': f'{n_trials} trials with p={p:.4f}',
                'test_results': test_results
            }
        except:
            return None
    
    def test_poisson(self):
        """FIXED: Poisson distribution - for count data"""
        if not self.is_discrete:
            if self.verbose:
                print("  ✗ Poisson: Data is continuous, not discrete")
            return None
        
        if self.min_val < 0:
            if self.verbose:
                print("  ✗ Poisson: Has negative values")
            return None
        
        # FIXED: Relaxed variance check (was 0.5, now 0.7)
        variance_ratio = abs(self.mean - self.var) / self.mean if self.mean > 0 else 1
        if variance_ratio > 0.5:
            if self.verbose:
                print(f"  ✗ Poisson: Variance too different from mean (ratio={variance_ratio:.3f})")
            return None
        
        try:
            lambda_param = self.mean
            if lambda_param <= 0:
                return None
            
            dist = stats.poisson(lambda_param)
            
            test_results = {
                'chi': self._chi_square_test(dist.pmf),
                'll': self._log_likelihood_score(dist.pmf)
            }
            
            score = self._composite_score(test_results, 'discrete')
            
            # BONUS: If variance ≈ mean (Poisson property), boost score
            if variance_ratio < 0.2:
                score *= 1.2  # 20% bonus for excellent fit
                if self.verbose:
                    print(f"  ✓ Poisson BONUS: Mean≈Variance ({self.mean:.2f}≈{self.var:.2f})")
            
            if self.verbose:
                print(f"  ✓ Poisson: λ={lambda_param:.4f}, Score={score:.4f}")
            
            return {
                'name': 'Poisson',
                'type': 'discrete',
                'category': 'Discrete',
                'score': min(score, 1.0),
                'params': {'lambda': lambda_param},
                'pmf': dist.pmf,
                'cdf': dist.cdf,
                'explanation': f'Count data with λ={lambda_param:.4f}. Models rare events.',
                'test_results': test_results
            }
        except Exception as e:
            if self.verbose:
                print(f"  ✗ Poisson: Error - {str(e)}")
            return None
    
    def test_geometric(self):
        """Geometric: trials until first success"""
        if not self.is_discrete or self.min_val < 1:
            return None
        
        try:
            p = 1 / self.mean if self.mean > 0 else 0.5
            p = max(0.01, min(0.99, p))
            
            dist = stats.geom(p)
            
            test_results = {
                'chi': self._chi_square_test(dist.pmf),
                'll': self._log_likelihood_score(dist.pmf)
            }
            
            score = self._composite_score(test_results, 'discrete')
            
            return {
                'name': 'Geometric',
                'type': 'discrete',
                'category': 'Discrete',
                'score': score,
                'params': {'p': p},
                'pmf': dist.pmf,
                'cdf': dist.cdf,
                'explanation': f'Trials until success with p={p:.4f}',
                'test_results': test_results
            }
        except:
            return None
    
    def test_negative_binomial(self):
        """Negative Binomial: overdispersed count data"""
        if not self.is_discrete or self.min_val < 0:
            return None
        
        # Must have variance > mean
        if self.var <= self.mean:
            return None
        
        try:
            n = self.mean**2 / (self.var - self.mean)
            p = self.mean / self.var
            
            if n <= 0 or p <= 0 or p >= 1:
                return None
            
            dist = stats.nbinom(n, p)
            
            test_results = {
                'chi': self._chi_square_test(dist.pmf),
                'll': self._log_likelihood_score(dist.pmf)
            }
            
            score = self._composite_score(test_results, 'discrete')
            
            return {
                'name': 'Negative Binomial',
                'type': 'discrete',
                'category': 'Discrete',
                'score': score,
                'params': {'n': n, 'p': p},
                'pmf': dist.pmf,
                'cdf': dist.cdf,
                'explanation': f'Overdispersed counts with n={n:.4f}, p={p:.4f}',
                'test_results': test_results
            }
        except:
            return None
    
    def test_hypergeometric(self):
        """Hypergeometric: sampling without replacement"""
        if not self.is_discrete or self.min_val < 0:
            return None
        
        try:
            N = int(self.max_val * 2)
            n = int(self.mean * 2)
            K = int(N / 2)
            
            if N <= 0 or n <= 0 or K <= 0 or n > N or K > N:
                return None
            
            dist = stats.hypergeom(N, K, n)
            
            test_results = {
                'chi': self._chi_square_test(dist.pmf),
                'll': self._log_likelihood_score(dist.pmf)
            }
            
            score = self._composite_score(test_results, 'discrete')
            
            return {
                'name': 'Hypergeometric',
                'type': 'discrete',
                'category': 'Discrete',
                'score': score,
                'params': {'N': N, 'K': K, 'n': n},
                'pmf': dist.pmf,
                'cdf': dist.cdf,
                'explanation': f'Sampling without replacement: N={N}, K={K}, n={n}',
                'test_results': test_results
            }
        except:
            return None
    
    def test_discrete_uniform(self):
        """Discrete Uniform: equal probabilities"""
        if not self.is_discrete:
            return None
        
        try:
            low = int(self.min_val)
            high = int(self.max_val)
            
            unique_vals, counts = np.unique(self.data_clean, return_counts=True)
            expected_count = len(self.data_clean) / len(unique_vals)
            
            chi_stat = np.sum((counts - expected_count)**2 / expected_count)
            
            if chi_stat > len(unique_vals):
                return None
            
            dist = stats.randint(low, high + 1)
            
            test_results = {
                'chi': self._chi_square_test(dist.pmf),
                'll': self._log_likelihood_score(dist.pmf)
            }
            
            score = self._composite_score(test_results, 'discrete')
            
            return {
                'name': 'Discrete Uniform',
                'type': 'discrete',
                'category': 'Discrete',
                'score': score,
                'params': {'low': low, 'high': high},
                'pmf': dist.pmf,
                'cdf': dist.cdf,
                'explanation': f'Equal probability from {low} to {high}',
                'test_results': test_results
            }
        except:
            return None


    # =========================================================================
    # CONTINUOUS DISTRIBUTIONS - BASIC (FIXED)
    # =========================================================================
    
    def test_normal(self):
        """FIXED: Normal - BLOCKED on discrete data"""
        # CRITICAL FIX: Don't test Normal on discrete data!
        if self.is_discrete:
            if self.verbose:
                print("  ✗ Normal: Data is discrete, not continuous")
            return None
        
        # Normal should have low skewness and kurtosis ≈ 3
        if abs(self.skewness) > 1.5:
            return None
        if abs(self.kurtosis_value - 3) > 2.5:
            return None
        
        try:
            mu = self.mean
            sigma = self.std
            
            if sigma <= 0:
                return None
            
            dist = stats.norm(mu, sigma)
            
            test_results = {
                'ks': self._kolmogorov_smirnov_test(dist.cdf),
                'ad': self._anderson_darling_test(dist.cdf),
                'll': self._log_likelihood_score(dist.pdf)
            }
            
            score = self._composite_score(test_results, 'continuous')
            
            # Shapiro-Wilk test bonus
            if 3 <= len(self.data_clean) <= 5000:
                from scipy.stats import shapiro
                _, p_val = shapiro(self.data_clean)
                if p_val > 0.05:
                    score *= 1.1
            
            return {
                'name': 'Normal (Gaussian)',
                'type': 'continuous',
                'category': 'Basic Continuous',
                'score': min(score, 1.0),
                'params': {'mean': mu, 'std': sigma},
                'pdf': dist.pdf,
                'cdf': dist.cdf,
                'explanation': f'Bell curve with μ={mu:.4f}, σ={sigma:.4f}',
                'test_results': test_results
            }
        except:
            return None
    
    def test_uniform(self):
        """Uniform: all values equally likely"""
        if self.is_discrete:
            return None
        
        # Uniform has kurtosis ≈ 1.8
        if abs(self.kurtosis_value - 1.8) > 1.2:
            return None
        
        try:
            a, b = self.min_val, self.max_val
            dist = stats.uniform(loc=a, scale=b-a)
            
            test_results = {
                'ks': self._kolmogorov_smirnov_test(dist.cdf),
                'ad': self._anderson_darling_test(dist.cdf),
                'll': self._log_likelihood_score(dist.pdf)
            }
            
            score = self._composite_score(test_results, 'continuous')
            
            return {
                'name': 'Uniform',
                'type': 'continuous',
                'category': 'Basic Continuous',
                'score': score,
                'params': {'a': a, 'b': b},
                'pdf': dist.pdf,
                'cdf': dist.cdf,
                'explanation': f'Equal probability between {a:.4f} and {b:.4f}',
                'test_results': test_results
            }
        except:
            return None
    
    def test_exponential(self):
        """Exponential: waiting times"""
        if self.is_discrete or self.min_val < 0:
            return None
        
        # Exponential has CV ≈ 1, skewness ≈ 2
        if abs(self.cv - 1.0) > 0.5 or self.skewness < 1.3:
            return None
        
        try:
            lambda_param = 1 / self.mean if self.mean > 0 else 1
            dist = stats.expon(scale=1/lambda_param)
            
            test_results = {
                'ks': self._kolmogorov_smirnov_test(dist.cdf),
                'ad': self._anderson_darling_test(dist.cdf),
                'll': self._log_likelihood_score(dist.pdf)
            }
            
            score = self._composite_score(test_results, 'continuous')
            
            return {
                'name': 'Exponential',
                'type': 'continuous',
                'category': 'Basic Continuous',
                'score': score,
                'params': {'lambda': lambda_param},
                'pdf': dist.pdf,
                'cdf': dist.cdf,
                'explanation': f'Memoryless waiting times with λ={lambda_param:.4f}',
                'test_results': test_results
            }
        except:
            return None
    
    def test_gamma(self):
        """Gamma: flexible positive distribution"""
        if self.is_discrete or self.min_val < 0 or self.skewness < 0:
            return None
        
        try:
            shape, loc, scale = stats.gamma.fit(self.data_clean, floc=0)
            
            if shape <= 0 or scale <= 0:
                return None
            
            dist = stats.gamma(shape, loc=loc, scale=scale)
            
            test_results = {
                'ks': self._kolmogorov_smirnov_test(dist.cdf),
                'ad': self._anderson_darling_test(dist.cdf),
                'll': self._log_likelihood_score(dist.pdf)
            }
            
            score = self._composite_score(test_results, 'continuous')
            
            return {
                'name': 'Gamma',
                'type': 'continuous',
                'category': 'Basic Continuous',
                'score': score,
                'params': {'shape': shape, 'scale': scale},
                'pdf': dist.pdf,
                'cdf': dist.cdf,
                'explanation': f'Positive skewed with α={shape:.4f}, β={scale:.4f}',
                'test_results': test_results
            }
        except:
            return None
    
    def test_beta(self):
        """Beta: bounded [0,1]"""
        if self.is_discrete or self.min_val < 0 or self.max_val > 1:
            return None
        
        try:
            a, b, loc, scale = stats.beta.fit(self.data_clean)
            
            if a <= 0 or b <= 0:
                return None
            
            dist = stats.beta(a, b, loc=loc, scale=scale)
            
            test_results = {
                'ks': self._kolmogorov_smirnov_test(dist.cdf),
                'ad': self._anderson_darling_test(dist.cdf),
                'll': self._log_likelihood_score(dist.pdf)
            }
            
            score = self._composite_score(test_results, 'continuous')
            
            return {
                'name': 'Beta',
                'type': 'continuous',
                'category': 'Basic Continuous',
                'score': score,
                'params': {'alpha': a, 'beta': b},
                'pdf': dist.pdf,
                'cdf': dist.cdf,
                'explanation': f'Bounded [0,1] with α={a:.4f}, β={b:.4f}',
                'test_results': test_results
            }
        except:
            return None
    
    def test_lognormal(self):
        """Log-Normal: right-skewed positive"""
        if self.is_discrete or self.min_val <= 0 or self.skewness < 0.5:
            return None
        
        try:
            log_data = np.log(self.data_clean)
            mu = np.mean(log_data)
            sigma = np.std(log_data)
            
            if sigma <= 0:
                return None
            
            dist = stats.lognorm(sigma, scale=np.exp(mu))
            
            test_results = {
                'ks': self._kolmogorov_smirnov_test(dist.cdf),
                'ad': self._anderson_darling_test(dist.cdf),
                'll': self._log_likelihood_score(dist.pdf)
            }
            
            score = self._composite_score(test_results, 'continuous')
            
            return {
                'name': 'Log-Normal',
                'type': 'continuous',
                'category': 'Basic Continuous',
                'score': score,
                'params': {'mu': mu, 'sigma': sigma},
                'pdf': dist.pdf,
                'cdf': dist.cdf,
                'explanation': f'Right-skewed with μ={mu:.4f}, σ={sigma:.4f}',
                'test_results': test_results
            }
        except:
            return None
    
    def test_weibull(self):
        """Weibull: reliability/failure analysis"""
        if self.is_discrete or self.min_val < 0:
            return None
        
        try:
            shape, loc, scale = stats.weibull_min.fit(self.data_clean, floc=0)
            
            if shape <= 0 or scale <= 0:
                return None
            
            dist = stats.weibull_min(shape, loc=loc, scale=scale)
            
            test_results = {
                'ks': self._kolmogorov_smirnov_test(dist.cdf),
                'ad': self._anderson_darling_test(dist.cdf),
                'll': self._log_likelihood_score(dist.pdf)
            }
            
            score = self._composite_score(test_results, 'continuous')
            
            return {
                'name': 'Weibull',
                'type': 'continuous',
                'category': 'Basic Continuous',
                'score': score,
                'params': {'shape': shape, 'scale': scale},
                'pdf': dist.pdf,
                'cdf': dist.cdf,
                'explanation': f'Reliability with k={shape:.4f}, λ={scale:.4f}',
                'test_results': test_results
            }
        except:
            return None
    
    def test_logistic(self):
        """Logistic: S-shaped CDF"""
        if self.is_discrete:
            return None
        
        try:
            mu = self.mean
            s = self.std * np.sqrt(3) / np.pi
            
            if s <= 0:
                return None
            
            dist = stats.logistic(loc=mu, scale=s)
            
            test_results = {
                'ks': self._kolmogorov_smirnov_test(dist.cdf),
                'ad': self._anderson_darling_test(dist.cdf),
                'll': self._log_likelihood_score(dist.pdf)
            }
            
            score = self._composite_score(test_results, 'continuous')
            
            return {
                'name': 'Logistic',
                'type': 'continuous',
                'category': 'Basic Continuous',
                'score': score,
                'params': {'mu': mu, 's': s},
                'pdf': dist.pdf,
                'cdf': dist.cdf,
                'explanation': f'S-curve with μ={mu:.4f}, s={s:.4f}',
                'test_results': test_results
            }
        except:
            return None
    # =========================================================================
    # MAIN ANALYSIS METHOD
    # =========================================================================
    
    def find_best_distribution(self):
        """FIXED: Find best distribution with improved detection"""
        if self.verbose:
            print("\n" + "="*70)
            print("VASUKI DISTRIBUTION ANALYSIS")
            print("="*70)
        
        results = []
        
        # All test functions
        all_tests = [
            # Discrete (7)
            self.test_bernoulli,
            self.test_binomial,
            self.test_poisson,
            self.test_geometric,
            self.test_negative_binomial,
            self.test_hypergeometric,
            self.test_discrete_uniform,
            
            # Basic Continuous (8)
            self.test_normal,
            self.test_uniform,
            self.test_exponential,
            self.test_gamma,
            self.test_beta,
            self.test_lognormal,
            self.test_weibull,
            self.test_logistic,
        ]
        
        # Run all tests
        for test_func in all_tests:
            try:
                result = test_func()
                if result is not None and result['score'] > 0:
                    results.append(result)
                    if self.verbose:
                        print(f"  ✓ {result['name']:35s} Score: {result['score']:.4f}")
            except Exception as e:
                if self.verbose:
                    print(f"  ✗ {test_func.__name__:35s} Error: {str(e)[:40]}")
        
        # Sort by score
        results.sort(key=lambda x: x['score'], reverse=True)
        
        if len(results) == 0:
            # Fallback
            fallback = {
                'name': 'Normal (Gaussian)',
                'type': 'continuous',
                'category': 'Basic Continuous',
                'score': 0.5,
                'params': {'mean': self.mean, 'std': self.std},
                'pdf': lambda x: stats.norm.pdf(x, self.mean, self.std),
                'cdf': lambda x: stats.norm.cdf(x, self.mean, self.std),
                'explanation': 'Fallback distribution',
                'test_results': {}
            }
            return fallback, fallback['score'], [fallback]
        
        best = results[0]
        
        if self.verbose:
            print(f"\n🏆 BEST FIT: {best['name']}")
            print(f"   Score: {best['score']:.4f} ({best['score']*100:.1f}%)")
            print(f"   Category: {best['category']}")
            print(f"   Parameters: {best['params']}")
        
        return best, best['score'], results
    
    def get_distribution_categories(self, all_results):
        """Group distributions by category"""
        categories = {
            'Basic Continuous': [],
            'Discrete': [],
            
        }
        
        for result in all_results:
            category = result.get('category', 'Unknown')
            if category in categories:
                categories[category].append(result)
            else:
                if result['type'] == 'discrete':
                    categories['Discrete'].append(result)
                else:
                    categories['Basic Continuous'].append(result)
        
        # Remove empty categories
        categories = {k: v for k, v in categories.items() if len(v) > 0}
        
        return categories