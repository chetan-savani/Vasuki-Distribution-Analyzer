import pandas as pd
import numpy as np
from distribution_analyzer import DistributionAnalyzer
from typing import Dict, List, Optional, Callable
import warnings
warnings.filterwarnings('ignore')


class BatchAnalyzer:
    """
    Analyze multiple columns in batch mode with progress tracking
    """
    
    def __init__(self, dataframe: pd.DataFrame):
        """
        Initialize batch analyzer
        
        Args:
            dataframe: Pandas DataFrame containing the data
        """
        self.df = dataframe
        self.batch_results = {}
        self.summary_df = None
        self.errors = {}
        
    def analyze_columns(
        self, 
        column_list: List[str], 
        progress_callback: Optional[Callable] = None,
        verbose: bool = False
    ) -> Dict:
        """
        Analyze multiple columns in batch
        
        Args:
            column_list: List of column names to analyze
            progress_callback: Optional callback function(current, total, column_name)
            verbose: Print detailed progress
            
        Returns:
            Dictionary with results for each column
        """
        total_columns = len(column_list)
        
        if verbose:
            print(f"\n{'='*80}")
            print(f"BATCH ANALYSIS: {total_columns} columns")
            print(f"{'='*80}\n")
        
        for idx, col_name in enumerate(column_list, 1):
            try:
                # Progress callback
                if progress_callback:
                    progress_callback(idx, total_columns, col_name)
                
                if verbose:
                    print(f"[{idx}/{total_columns}] Analyzing: {col_name}...")
                
                # Get column data
                data = self.df[col_name].dropna().values
                
                # Validate data
                if len(data) < 10:
                    self.errors[col_name] = f"Insufficient data ({len(data)} points, need ≥10)"
                    if verbose:
                        print(f"  ⚠️ Skipped - {self.errors[col_name]}")
                    continue
                
                # Run analysis
                analyzer = DistributionAnalyzer(data, verbose=False)
                best, score, all_results = analyzer.find_best_distribution()
                categories = analyzer.get_distribution_categories(all_results)
                
                # Store results
                self.batch_results[col_name] = {
                    'data': data,
                    'best': best,
                    'score': score,
                    'all_results': all_results,
                    'categories': categories,
                    'statistics': {
                        'mean': np.mean(data),
                        'std': np.std(data),
                        'min': np.min(data),
                        'max': np.max(data),
                        'median': np.median(data),
                        'n': len(data)
                    },
                    'status': 'success'
                }
                
                if verbose:
                    print(f"  ✅ {best['name']} (score: {score:.4f})")
                
            except Exception as e:
                self.errors[col_name] = str(e)
                if verbose:
                    print(f"  ❌ Error: {str(e)[:60]}")
        
        if verbose:
            print(f"\n{'='*80}")
            print(f"COMPLETED: {len(self.batch_results)}/{total_columns} successful")
            if self.errors:
                print(f"ERRORS: {len(self.errors)} columns failed")
            print(f"{'='*80}\n")
        
        return self.batch_results
    
    def get_summary_dataframe(self) -> pd.DataFrame:
        """
        Create summary DataFrame with all results
        
        Returns:
            DataFrame with summary of all analyses
        """
        if not self.batch_results:
            return pd.DataFrame()
        
        summary_data = []
        
        for col_name, result in self.batch_results.items():
            best = result['best']
            stats = result['statistics']
            
            summary_data.append({
                'Column': col_name,
                'Best Distribution': best['name'],
                'Category': best.get('category', 'Unknown'),
                'Type': best['type'].title(),
                'Fit Score': round(best['score'], 4),
                'Fit %': f"{best['score']*100:.1f}%",
                'Mean': round(stats['mean'], 4),
                'Std Dev': round(stats['std'], 4),
                'Min': round(stats['min'], 4),
                'Max': round(stats['max'], 4),
                'Sample Size': stats['n']
            })
        
        self.summary_df = pd.DataFrame(summary_data)
        return self.summary_df
    
    def get_comparison_metrics(self) -> Dict:
        """
        Get comparison metrics across all columns
        
        Returns:
            Dictionary with comparison statistics
        """
        if not self.batch_results:
            return {}
        
        distributions = [r['best']['name'] for r in self.batch_results.values()]
        scores = [r['score'] for r in self.batch_results.values()]
        categories = [r['best'].get('category', 'Unknown') for r in self.batch_results.values()]
        
        return {
            'total_columns': len(self.batch_results),
            'unique_distributions': len(set(distributions)),
            'distribution_frequency': pd.Series(distributions).value_counts().to_dict(),
            'category_frequency': pd.Series(categories).value_counts().to_dict(),
            'average_fit_score': np.mean(scores),
            'min_fit_score': np.min(scores),
            'max_fit_score': np.max(scores),
            'best_fitting_column': max(self.batch_results.items(), key=lambda x: x[1]['score'])[0],
            'worst_fitting_column': min(self.batch_results.items(), key=lambda x: x[1]['score'])[0]
        }
    
    def get_distribution_frequency(self) -> pd.DataFrame:
        """
        Get frequency table of distributions across columns
        
        Returns:
            DataFrame with distribution counts
        """
        if not self.batch_results:
            return pd.DataFrame()
        
        dist_counts = {}
        
        for result in self.batch_results.values():
            dist_name = result['best']['name']
            if dist_name in dist_counts:
                dist_counts[dist_name] += 1
            else:
                dist_counts[dist_name] = 1
        
        df = pd.DataFrame([
            {'Distribution': k, 'Count': v, 'Percentage': f"{v/len(self.batch_results)*100:.1f}%"}
            for k, v in sorted(dist_counts.items(), key=lambda x: x[1], reverse=True)
        ])
        
        return df
    
    def export_to_excel(self, filename: str) -> str:
        """
        Export batch results to Excel (basic version)
        Use excel_exporter.py for advanced formatting
        
        Args:
            filename: Output filename
            
        Returns:
            Filepath of saved file
        """
        if not self.batch_results:
            raise ValueError("No results to export")
        
        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            # Summary sheet
            summary_df = self.get_summary_dataframe()
            summary_df.to_excel(writer, sheet_name='Summary', index=False)
            
            # Distribution frequency
            freq_df = self.get_distribution_frequency()
            freq_df.to_excel(writer, sheet_name='Distribution Frequency', index=False)
            
            # Individual column sheets (top 10 for each)
            for col_name, result in self.batch_results.items():
                # Clean sheet name (Excel has 31 char limit)
                sheet_name = col_name[:27] + '...' if len(col_name) > 30 else col_name
                
                # Top 10 distributions for this column
                top_10 = result['all_results'][:10]
                col_df = pd.DataFrame([
                    {
                        'Rank': i+1,
                        'Distribution': d['name'],
                        'Score': round(d['score'], 4),
                        'Category': d.get('category', 'N/A')
                    }
                    for i, d in enumerate(top_10)
                ])
                
                col_df.to_excel(writer, sheet_name=sheet_name, index=False)
        
        return filename
    
    def get_parameter_comparison(self) -> pd.DataFrame:
        """
        Compare fitted parameters across columns
        
        Returns:
            DataFrame with parameters for each column
        """
        if not self.batch_results:
            return pd.DataFrame()
        
        param_data = []
        
        for col_name, result in self.batch_results.items():
            best = result['best']
            params = best['params']
            
            row = {
                'Column': col_name,
                'Distribution': best['name'],
                'Score': round(best['score'], 4)
            }
            
            # Add parameters
            for param_name, param_value in params.items():
                if isinstance(param_value, (int, float)):
                    row[param_name] = round(param_value, 4)
                else:
                    row[param_name] = param_value
            
            param_data.append(row)
        
        return pd.DataFrame(param_data)
    
    def get_columns_by_distribution(self, distribution_name: str) -> List[str]:
        """
        Get all columns that fit a specific distribution
        
        Args:
            distribution_name: Name of distribution
            
        Returns:
            List of column names
        """
        return [
            col_name for col_name, result in self.batch_results.items()
            if result['best']['name'] == distribution_name
        ]
    
    def get_columns_by_category(self, category: str) -> List[str]:
        """
        Get all columns in a specific category (Discrete/Continuous)
        
        Args:
            category: Category name
            
        Returns:
            List of column names
        """
        return [
            col_name for col_name, result in self.batch_results.items()
            if result['best'].get('category', '') == category
        ]
    
    def filter_by_score(self, min_score: float = 0.0, max_score: float = 1.0) -> Dict:
        """
        Filter results by fit score range
        
        Args:
            min_score: Minimum score threshold
            max_score: Maximum score threshold
            
        Returns:
            Filtered results dictionary
        """
        return {
            col_name: result for col_name, result in self.batch_results.items()
            if min_score <= result['score'] <= max_score
        }
    
    def get_statistics_summary(self) -> pd.DataFrame:
        """
        Get statistical summary across all columns
        
        Returns:
            DataFrame with descriptive statistics
        """
        if not self.batch_results:
            return pd.DataFrame()
        
        stats_data = []
        
        for col_name, result in self.batch_results.items():
            stats = result['statistics']
            stats_data.append({
                'Column': col_name,
                'Mean': round(stats['mean'], 4),
                'Median': round(stats['median'], 4),
                'Std Dev': round(stats['std'], 4),
                'Min': round(stats['min'], 4),
                'Max': round(stats['max'], 4),
                'Range': round(stats['max'] - stats['min'], 4),
                'CV': round(stats['std'] / stats['mean'] if stats['mean'] != 0 else 0, 4),
                'N': stats['n']
            })
        
        return pd.DataFrame(stats_data)
    
    def __len__(self):
        """Return number of analyzed columns"""
        return len(self.batch_results)
    
    def __repr__(self):
        """String representation"""
        return f"BatchAnalyzer(columns={len(self.batch_results)}, errors={len(self.errors)})"