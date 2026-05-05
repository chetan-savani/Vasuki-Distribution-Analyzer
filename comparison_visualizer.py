import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import Dict, List, Optional


class ComparisonVisualizer:
    """
    Create comparison visualizations for batch analysis results
    """
    
    def __init__(self, batch_results: Dict):
        """
        Initialize visualizer with batch results
        
        Args:
            batch_results: Dictionary from BatchAnalyzer.analyze_columns()
        """
        self.batch_results = batch_results
        self.colors = self._get_color_palette()
    
    def _get_color_palette(self, n_colors: int = 20) -> List[str]:
        """
        Get attractive color palette
        
        Args:
            n_colors: Number of colors needed
            
        Returns:
            List of hex color codes
        """
        return [
            '#667eea', '#764ba2', '#f093fb', '#4facfe',
            '#fa709a', '#fee140', '#30cfd0', '#a8edea',
            '#ff6b6b', '#4ecdc4', '#45b7d1', '#96ceb4',
            '#ffeaa7', '#dfe6e9', '#74b9ff', '#a29bfe',
            '#fd79a8', '#fdcb6e', '#e17055', '#00b894'
        ] * (n_colors // 20 + 1)
    
    def create_comparison_heatmap(self) -> go.Figure:
        """
        Create heatmap showing fit scores for all columns vs distributions
        
        Returns:
            Plotly Figure object
        """
        if not self.batch_results:
            return go.Figure()
        
        # Get all unique distributions across all columns
        all_distributions = set()
        for result in self.batch_results.values():
            for dist in result['all_results'][:10]:  # Top 10 per column
                all_distributions.add(dist['name'])
        
        all_distributions = sorted(all_distributions)
        columns = list(self.batch_results.keys())
        
        # Build matrix
        matrix = []
        for dist_name in all_distributions:
            row = []
            for col_name in columns:
                # Find score for this distribution in this column
                scores = [
                    d['score'] for d in self.batch_results[col_name]['all_results']
                    if d['name'] == dist_name
                ]
                row.append(scores[0] if scores else 0)
            matrix.append(row)
        
        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=matrix,
            x=columns,
            y=all_distributions,
            colorscale='RdYlGn',
            text=[[f"{val:.3f}" for val in row] for row in matrix],
            texttemplate='%{text}',
            textfont={"size": 10},
            colorbar=dict(title="Fit Score")
        ))
        
        fig.update_layout(
            title='📊 Distribution Fit Scores Heatmap',
            xaxis_title='Columns',
            yaxis_title='Distributions',
            height=max(500, len(all_distributions) * 25),
            template='plotly_white',
            font=dict(family='Inter', size=11)
        )
        
        return fig
    
    def create_distribution_family_chart(self) -> go.Figure:
        """
        Create bar chart showing distribution family frequency
        
        Returns:
            Plotly Figure object
        """
        if not self.batch_results:
            return go.Figure()
        
        # Count distributions
        dist_counts = {}
        for result in self.batch_results.values():
            dist_name = result['best']['name']
            dist_counts[dist_name] = dist_counts.get(dist_name, 0) + 1
        
        # Sort by count
        sorted_dists = sorted(dist_counts.items(), key=lambda x: x[1], reverse=True)
        distributions = [d[0] for d in sorted_dists]
        counts = [d[1] for d in sorted_dists]
        
        # Create bar chart
        fig = go.Figure(data=[
            go.Bar(
                x=counts,
                y=distributions,
                orientation='h',
                marker=dict(
                    color=counts,
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(title="Count")
                ),
                text=counts,
                textposition='outside'
            )
        ])
        
        fig.update_layout(
            title='📈 Distribution Family Frequency',
            xaxis_title='Number of Columns',
            yaxis_title='Distribution',
            height=max(400, len(distributions) * 30),
            template='plotly_white',
            font=dict(family='Inter', size=11),
            showlegend=False
        )
        
        return fig
    
    def create_score_comparison_chart(self) -> go.Figure:
        """
        Create bar chart comparing fit scores across columns
        
        Returns:
            Plotly Figure object
        """
        if not self.batch_results:
            return go.Figure()
        
        columns = list(self.batch_results.keys())
        scores = [result['score'] for result in self.batch_results.values()]
        dist_names = [result['best']['name'] for result in self.batch_results.values()]
        
        # Color code by score quality
        colors = [
            '#2ecc71' if s >= 0.8 else '#f39c12' if s >= 0.6 else '#e74c3c'
            for s in scores
        ]
        
        fig = go.Figure(data=[
            go.Bar(
                x=columns,
                y=scores,
                marker=dict(color=colors, line=dict(color='white', width=2)),
                text=[f"{s:.3f}<br>{d}" for s, d in zip(scores, dist_names)],
                textposition='outside',
                hovertemplate='<b>%{x}</b><br>Score: %{y:.4f}<extra></extra>'
            )
        ])
        
        fig.update_layout(
            title='🎯 Fit Score Comparison by Column',
            xaxis_title='Column',
            yaxis_title='Fit Score',
            yaxis=dict(range=[0, 1.1]),
            height=500,
            template='plotly_white',
            font=dict(family='Inter', size=11),
            showlegend=False
        )
        
        # Add threshold lines
        fig.add_hline(y=0.8, line_dash="dash", line_color="green", 
                     annotation_text="Excellent (0.8+)")
        fig.add_hline(y=0.6, line_dash="dash", line_color="orange", 
                     annotation_text="Good (0.6+)")
        
        return fig
    
    def create_side_by_side_distributions(self, max_columns: int = 4) -> go.Figure:
        """
        Create side-by-side distribution plots for multiple columns
        
        Args:
            max_columns: Maximum number of columns to show
            
        Returns:
            Plotly Figure with subplots
        """
        if not self.batch_results:
            return go.Figure()
        
        # Limit columns
        columns = list(self.batch_results.keys())[:max_columns]
        n_cols = len(columns)
        
        # Calculate subplot grid
        n_rows = (n_cols + 1) // 2
        n_plot_cols = min(2, n_cols)
        
        fig = make_subplots(
            rows=n_rows, 
            cols=n_plot_cols,
            subplot_titles=[f"{col}<br>{self.batch_results[col]['best']['name']}" 
                          for col in columns]
        )
        
        for idx, col_name in enumerate(columns, 1):
            row = (idx - 1) // n_plot_cols + 1
            col = (idx - 1) % n_plot_cols + 1
            
            result = self.batch_results[col_name]
            data = result['data']
            best = result['best']
            
            # Histogram
            hist_vals, bins = np.histogram(data, bins=30, density=True)
            bin_centers = (bins[:-1] + bins[1:]) / 2
            
            fig.add_trace(
                go.Bar(
                    x=bin_centers, 
                    y=hist_vals, 
                    name=f'{col_name} Data',
                    marker=dict(color='rgba(79,172,254,0.6)'),
                    showlegend=False
                ),
                row=row, col=col
            )
            
            # Fitted distribution
            x_range = np.linspace(data.min(), data.max(), 200)
            if best['type'] == 'continuous':
                y_fit = best['pdf'](x_range)
                fig.add_trace(
                    go.Scatter(
                        x=x_range, 
                        y=y_fit, 
                        mode='lines',
                        name=f'{best["name"]} Fit',
                        line=dict(color='#fa709a', width=3),
                        showlegend=False
                    ),
                    row=row, col=col
                )
        
        fig.update_layout(
            title='📊 Side-by-Side Distribution Comparisons',
            height=n_rows * 350,
            template='plotly_white',
            font=dict(family='Inter', size=10),
            showlegend=False
        )
        
        fig.update_xaxes(showgrid=True, gridcolor='#e2e8f0')
        fig.update_yaxes(showgrid=True, gridcolor='#e2e8f0')
        
        return fig
    
    def create_parameter_comparison_table(self) -> go.Figure:
        """
        Create visual table comparing fitted parameters
        
        Returns:
            Plotly Figure object
        """
        if not self.batch_results:
            return go.Figure()
        
        # Build parameter data
        param_data = {
            'Column': [],
            'Distribution': [],
            'Score': []
        }
        
        all_param_names = set()
        
        for col_name, result in self.batch_results.items():
            param_data['Column'].append(col_name)
            param_data['Distribution'].append(result['best']['name'])
            param_data['Score'].append(f"{result['score']:.4f}")
            
            # Collect parameter names
            for param_name in result['best']['params'].keys():
                all_param_names.add(param_name)
        
        # Add parameter columns
        for param_name in sorted(all_param_names):
            param_data[param_name] = []
            
            for col_name in param_data['Column']:
                result = self.batch_results[col_name]
                params = result['best']['params']
                
                if param_name in params:
                    val = params[param_name]
                    if isinstance(val, float):
                        param_data[param_name].append(f"{val:.4f}")
                    else:
                        param_data[param_name].append(str(val))
                else:
                    param_data[param_name].append('-')
        
        # Create table
        header_values = list(param_data.keys())
        cell_values = [param_data[k] for k in header_values]
        
        fig = go.Figure(data=[go.Table(
            header=dict(
                values=[f'<b>{h}</b>' for h in header_values],
                fill_color='#667eea',
                font=dict(color='white', size=12),
                align='left'
            ),
            cells=dict(
                values=cell_values,
                fill_color=[['#f0f2f6', 'white'] * len(param_data['Column'])],
                align='left',
                font=dict(size=11)
            )
        )])
        
        fig.update_layout(
            title='⚙️ Parameter Comparison Table',
            height=max(400, len(param_data['Column']) * 35 + 100),
            template='plotly_white'
        )
        
        return fig
    
    def create_category_pie_chart(self) -> go.Figure:
        """
        Create pie chart showing distribution categories
        
        Returns:
            Plotly Figure object
        """
        if not self.batch_results:
            return go.Figure()
        
        # Count categories
        category_counts = {}
        for result in self.batch_results.values():
            category = result['best'].get('category', 'Unknown')
            category_counts[category] = category_counts.get(category, 0) + 1
        
        labels = list(category_counts.keys())
        values = list(category_counts.values())
        
        fig = go.Figure(data=[go.Pie(
            labels=labels,
            values=values,
            marker=dict(colors=self.colors[:len(labels)]),
            textinfo='label+percent+value',
            hovertemplate='<b>%{label}</b><br>Count: %{value}<br>Percentage: %{percent}<extra></extra>'
        )])
        
        fig.update_layout(
            title='📊 Distribution Categories',
            height=500,
            template='plotly_white',
            font=dict(family='Inter', size=12)
        )
        
        return fig
    
    def create_statistics_comparison(self) -> go.Figure:
        """
        Create grouped bar chart comparing statistics across columns
        
        Returns:
            Plotly Figure object
        """
        if not self.batch_results:
            return go.Figure()
        
        columns = list(self.batch_results.keys())
        
        # Extract statistics
        means = [result['statistics']['mean'] for result in self.batch_results.values()]
        stds = [result['statistics']['std'] for result in self.batch_results.values()]
        
        fig = go.Figure(data=[
            go.Bar(name='Mean', x=columns, y=means, marker_color='#4facfe'),
            go.Bar(name='Std Dev', x=columns, y=stds, marker_color='#fa709a')
        ])
        
        fig.update_layout(
            title='📊 Statistics Comparison',
            xaxis_title='Column',
            yaxis_title='Value',
            barmode='group',
            height=500,
            template='plotly_white',
            font=dict(family='Inter', size=11),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            )
        )
        
        return fig
    
    def create_score_distribution_boxplot(self) -> go.Figure:
        """
        Create box plot showing distribution of fit scores
        
        Returns:
            Plotly Figure object
        """
        if not self.batch_results:
            return go.Figure()
        
        # Collect all scores by distribution type
        discrete_scores = []
        continuous_scores = []
        
        for result in self.batch_results.values():
            if result['best']['type'] == 'discrete':
                discrete_scores.append(result['score'])
            else:
                continuous_scores.append(result['score'])
        
        fig = go.Figure()
        
        if discrete_scores:
            fig.add_trace(go.Box(
                y=discrete_scores,
                name='Discrete',
                marker_color='#667eea',
                boxmean='sd'
            ))
        
        if continuous_scores:
            fig.add_trace(go.Box(
                y=continuous_scores,
                name='Continuous',
                marker_color='#fa709a',
                boxmean='sd'
            ))
        
        fig.update_layout(
            title='📊 Fit Score Distribution by Type',
            yaxis_title='Fit Score',
            yaxis=dict(range=[0, 1]),
            height=500,
            template='plotly_white',
            font=dict(family='Inter', size=11),
            showlegend=True
        )
        
        return fig