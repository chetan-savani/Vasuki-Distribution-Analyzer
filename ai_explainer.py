import os
from pathlib import Path

class AIExplainer:
    """Generate natural language explanations for distributions"""
    
    def __init__(self, use_openai=False, api_key=None):
        self.use_openai = use_openai
        self.api_key = api_key
        self.prompts_dir = Path(__file__).parent / "system_prompts"
        
        # Load master prompt
        self.master_prompt = self._load_prompt("master_prompt.txt")
        
        # Map distribution names to prompt files
        self.prompt_files = {
            # Discrete
            'Bernoulli': 'discrete/bernoulli_prompt.txt',
            'Binomial': 'discrete/binomial_prompt.txt',
            'Poisson': 'discrete/poisson_prompt.txt',
            'Geometric': 'discrete/geometric_prompt.txt',
            'Negative Binomial': 'discrete/negative_binomial_prompt.txt',
            'Hypergeometric': 'discrete/hypergeometric_prompt.txt',
            'Discrete Uniform': 'discrete/discrete_uniform_prompt.txt',
            
            # Continuous
            'Normal (Gaussian)': 'continuous/normal_prompt.txt',
            'Uniform': 'continuous/uniform_continuous_prompt.txt',
            'Exponential': 'continuous/exponential_prompt.txt',
            'Gamma': 'continuous/gamma_prompt.txt',
            'Beta': 'continuous/beta_prompt.txt',
            'Log-Normal': 'continuous/lognormal_prompt.txt',
            'Weibull': 'continuous/weibull_prompt.txt',
            'Logistic': 'continuous/logistic_prompt.txt',  
            
        }
        
        if self.use_openai and self.api_key:
            try:
                from openai import OpenAI
                self.client = OpenAI(api_key=self.api_key)
                self.enabled = True
            except Exception as e:
                print(f"⚠️ OpenAI initialization failed: {e}")
                self.enabled = False
        else:
            self.enabled = False
    
    def _load_prompt(self, filename):
        """Load prompt from file"""
        try:
            filepath = self.prompts_dir / filename
            if filepath.exists():
                with open(filepath, 'r', encoding='utf-8') as f:
                    return f.read()
            return ""
        except Exception as e:
            print(f"⚠️ Failed to load {filename}: {e}")
            return ""
    
    def generate_explanation(self, distribution_name, category, params, statistics):
        """
        Generate AI explanation for a distribution
        
        Args:
            distribution_name: Name of the distribution
            category: Category (e.g., 'Discrete', 'Continuous')
            params: Dictionary of fitted parameters
            statistics: Dictionary of data statistics (mean, std, etc.)
        
        Returns:
            str: Natural language explanation
        """
        if not self.enabled:
            return self._generate_fallback_explanation(distribution_name, params, statistics)
        
        # Get distribution-specific prompt
        prompt_file = self.prompt_files.get(distribution_name, None)
        distribution_prompt = ""
        
        if prompt_file:
            distribution_prompt = self._load_prompt(prompt_file)
        
        # Format parameters nicely
        param_str = ", ".join([f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" 
                               for k, v in params.items()])
        
        # Build user prompt
        user_prompt = f"""
Analyze this distribution fit:

Distribution: {distribution_name}
Category: {category}
Parameters: {param_str}

Data Statistics:
- Mean: {statistics.get('mean', 'N/A'):.4f}
- Std Dev: {statistics.get('std', 'N/A'):.4f}
- Min: {statistics.get('min', 'N/A'):.4f}
- Max: {statistics.get('max', 'N/A'):.4f}
- Sample Size: {statistics.get('n', 'N/A')}

Please provide a clear, friendly explanation (200-250 words) that includes:
1. Why this data follows the {distribution_name} distribution
2. What this means in practical, real-world terms
3. 2-3 concrete examples of where this pattern appears
4. Key insights the user should know

Use conversational language and avoid heavy math. Focus on intuition and practical understanding.
"""
        
        try:
            # Combine master prompt with distribution-specific guidance
            system_message = self.master_prompt
            if distribution_prompt:
                system_message += f"\n\n{distribution_prompt}"
            
            # Call OpenAI API
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",  # Fast and cost-effective
                messages=[
                    {"role": "system", "content": system_message},
                    {"role": "user", "content": user_prompt}
                ],
                max_tokens=600,
                temperature=0.7
            )
            
            explanation = response.choices[0].message.content.strip()
            return explanation
            
        except Exception as e:
            print(f"⚠️ OpenAI API error: {e}")
            return self._generate_fallback_explanation(distribution_name, params, statistics)
    
    def _generate_fallback_explanation(self, distribution_name, params, statistics):
        """Generate basic explanation without AI"""
        param_str = ", ".join([f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" 
                               for k, v in params.items()])
        
        mean = statistics.get('mean', 'N/A')
        std = statistics.get('std', 'N/A')
        n = statistics.get('n', 'N/A')
        
        return f"""
**{distribution_name} Distribution**

Your data has been successfully fitted to the **{distribution_name}** distribution with the following parameters: {param_str}.

**Key Statistics:**
- Mean: {mean:.4f}
- Standard Deviation: {std:.4f}
- Sample Size: {n}

The {distribution_name} distribution is commonly used in statistical analysis and has specific mathematical properties that match the patterns observed in your data.

**💡 Tip:** To get detailed AI-powered explanations about why your data follows this distribution and what it means in practical terms, add your OpenAI API key to the `.env` file.

This distribution provides a good mathematical model for understanding and predicting patterns in your data.
""" 
    def generate_batch_explanations(self, batch_results, max_explanations=5):
        """
        Generate AI explanations for multiple columns efficiently
        Only generates for top N columns to save API costs
        
        Args:
            batch_results: Dictionary from BatchAnalyzer
            max_explanations: Maximum number of explanations to generate (default: 5)
        
        Returns:
            Dictionary mapping column names to explanations
        """
        if not self.enabled:
            return {}
        
        explanations = {}
        
        # Sort columns by fit score and take top N
        sorted_results = sorted(
            batch_results.items(),
            key=lambda x: x[1]['score'],
            reverse=True
        )[:max_explanations]
        
        print(f"🤖 Generating AI explanations for top {len(sorted_results)} columns...")
        
        for col_name, result in sorted_results:
            try:
                print(f"  → {col_name}...")
                
                explanation = self.generate_explanation(
                    distribution_name=result['best']['name'],
                    category=result['best']['category'],
                    params=result['best']['params'],
                    statistics=result['statistics']
                )
                
                explanations[col_name] = explanation
                
            except Exception as e:
                print(f"  ⚠️ Failed for {col_name}: {e}")
                explanations[col_name] = f"AI explanation unavailable for this column."
        
        print(f"✅ Generated {len(explanations)} explanations")
        
        return explanations
    
    def generate_batch_summary(self, batch_results, batch_analyzer):
        """
        Generate an AI-powered summary of the entire batch analysis
        
        Args:
            batch_results: Dictionary from BatchAnalyzer
            batch_analyzer: BatchAnalyzer instance
        
        Returns:
            str: Executive summary of batch analysis
        """
        if not self.enabled:
            return self._generate_fallback_batch_summary(batch_results, batch_analyzer)
        
        # Get comparison metrics
        comparison = batch_analyzer.get_comparison_metrics()
        dist_freq = batch_analyzer.get_distribution_frequency()
        
        # Build prompt
        user_prompt = f"""
Analyze this batch distribution analysis and provide an executive summary:

ANALYSIS SCOPE:
- Total Columns: {comparison['total_columns']}
- Unique Distributions: {comparison['unique_distributions']}
- Average Fit Score: {comparison['average_fit_score']:.4f}

DISTRIBUTION BREAKDOWN:
{dist_freq.to_string()}

TOP PERFORMERS:
- Best Column: {comparison['best_fitting_column']} (score: {batch_results[comparison['best_fitting_column']]['score']:.4f})
- Worst Column: {comparison['worst_fitting_column']} (score: {batch_results[comparison['worst_fitting_column']]['score']:.4f})

Please provide a clear, executive-level summary (250-300 words) that includes:
1. Overall assessment of the dataset's statistical diversity
2. What the distribution patterns reveal about the data
3. Key insights from the most common distributions
4. Practical implications for analysis and decision-making
5. Recommendations for next steps

Use professional, business-friendly language. Focus on actionable insights.
"""
        
        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": self.master_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                max_tokens=800,
                temperature=0.7
            )
            
            summary = response.choices[0].message.content.strip()
            return summary
            
        except Exception as e:
            print(f"⚠️ AI batch summary failed: {e}")
            return self._generate_fallback_batch_summary(batch_results, batch_analyzer)
    
    def _generate_fallback_batch_summary(self, batch_results, batch_analyzer):
        """Generate basic batch summary without AI"""
        comparison = batch_analyzer.get_comparison_metrics()
        dist_freq = batch_analyzer.get_distribution_frequency()
        
        top_dist = dist_freq.iloc[0] if len(dist_freq) > 0 else None
        
        summary = f"""
**Batch Analysis Summary**

This analysis examined {comparison['total_columns']} columns and identified {comparison['unique_distributions']} different distribution types. The average fit quality across all columns is {comparison['average_fit_score']:.4f} ({comparison['average_fit_score']*100:.1f}%), indicating {'excellent' if comparison['average_fit_score'] >= 0.8 else 'good' if comparison['average_fit_score'] >= 0.6 else 'moderate'} overall fit quality.

The most common distribution is **{top_dist['Distribution'] if top_dist is not None else 'N/A'}**, appearing in {top_dist['Count'] if top_dist is not None else 0} columns. This suggests a predominant pattern in your dataset that follows this mathematical model.

**Best Performing Column:** {comparison['best_fitting_column']}
**Review Recommended:** {comparison['worst_fitting_column']}

**Key Takeaway:** Your dataset exhibits diverse statistical patterns requiring multiple distribution models. This diversity is normal for real-world data and indicates the need for individualized analysis approaches.

**💡 Tip:** Enable AI-powered analysis by adding your OpenAI API key to get deeper insights and recommendations.
"""
        
        return summary
    
    def generate_column_comparison(self, batch_results, column1, column2):
        """
        Generate AI-powered comparison between two columns
        
        Args:
            batch_results: Dictionary from BatchAnalyzer
            column1: First column name
            column2: Second column name
        
        Returns:
            str: Comparison explanation
        """
        if not self.enabled:
            return self._generate_fallback_comparison(batch_results, column1, column2)
        
        if column1 not in batch_results or column2 not in batch_results:
            return "One or both columns not found in batch results."
        
        result1 = batch_results[column1]
        result2 = batch_results[column2]
        
        user_prompt = f"""
Compare these two columns from a statistical analysis:

COLUMN 1: {column1}
- Distribution: {result1['best']['name']}
- Fit Score: {result1['score']:.4f}
- Mean: {result1['statistics']['mean']:.4f}
- Std Dev: {result1['statistics']['std']:.4f}

COLUMN 2: {column2}
- Distribution: {result2['best']['name']}
- Fit Score: {result2['score']:.4f}
- Mean: {result2['statistics']['mean']:.4f}
- Std Dev: {result2['statistics']['std']:.4f}

Please provide a brief comparison (150-200 words) explaining:
1. Key differences in their statistical patterns
2. What these different distributions suggest about the underlying data
3. Whether they might be related or independent
4. Any practical implications of these differences

Keep it concise and business-friendly.
"""
        
        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": self.master_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                max_tokens=500,
                temperature=0.7
            )
            
            comparison = response.choices[0].message.content.strip()
            return comparison
            
        except Exception as e:
            print(f"⚠️ AI comparison failed: {e}")
            return self._generate_fallback_comparison(batch_results, column1, column2)
    
    def _generate_fallback_comparison(self, batch_results, column1, column2):
        """Generate basic comparison without AI"""
        if column1 not in batch_results or column2 not in batch_results:
            return "Column(s) not found in results."
        
        result1 = batch_results[column1]
        result2 = batch_results[column2]
        
        same_dist = result1['best']['name'] == result2['best']['name']
        
        comparison = f"""
**Column Comparison: {column1} vs {column2}**

**{column1}:**
- Distribution: {result1['best']['name']}
- Fit Score: {result1['score']:.4f}
- Mean: {result1['statistics']['mean']:.4f}

**{column2}:**
- Distribution: {result2['best']['name']}
- Fit Score: {result2['score']:.4f}
- Mean: {result2['statistics']['mean']:.4f}

**Key Finding:** These columns {'follow the SAME distribution pattern' if same_dist else 'follow DIFFERENT distribution patterns'}, {'suggesting similar underlying processes' if same_dist else 'suggesting different underlying processes'}.

**💡 Tip:** Enable AI-powered analysis for deeper comparative insights.
"""
        
        return comparison
    
    def get_distribution_insight(self, distribution_name):
        """
        Get general insights about a specific distribution type
        
        Args:
            distribution_name: Name of the distribution
        
        Returns:
            str: General information about the distribution
        """
        if not self.enabled:
            return self._generate_fallback_insight(distribution_name)
        
        user_prompt = f"""
Provide a brief, accessible overview of the {distribution_name} distribution (150-200 words):

1. What kind of data typically follows this distribution?
2. 2-3 real-world examples
3. Key characteristics
4. When to use it in analysis

Keep it simple and practical for business users.
"""
        
        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": self.master_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                max_tokens=400,
                temperature=0.7
            )
            
            insight = response.choices[0].message.content.strip()
            return insight
            
        except Exception as e:
            print(f"⚠️ AI insight failed: {e}")
            return self._generate_fallback_insight(distribution_name)
    
    def _generate_fallback_insight(self, distribution_name):
        """Generate basic insight without AI"""
        return f"""
**{distribution_name} Distribution**

The {distribution_name} distribution is a probability distribution used in statistical analysis. It has specific mathematical properties that make it suitable for modeling certain types of data patterns.

Common applications include data analysis, predictive modeling, and statistical inference.

**💡 Tip:** Enable AI-powered analysis to get detailed insights about this distribution and when to use it.
"""