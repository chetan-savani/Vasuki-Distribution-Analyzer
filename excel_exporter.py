import pandas as pd
import numpy as np
from typing import Dict
import xlsxwriter
from datetime import datetime


class ExcelExporter:
    """
    Create formatted Excel reports for batch analysis results
    """
    
    def __init__(self, batch_results: Dict):
        """
        Initialize Excel exporter
        
        Args:
            batch_results: Dictionary from BatchAnalyzer.analyze_columns()
        """
        self.batch_results = batch_results
        self.workbook = None
        self.formats = {}
    
    def _create_formats(self, workbook):
        """Create cell formats for Excel"""
        self.formats = {
            'title': workbook.add_format({
                'bold': True,
                'font_size': 16,
                'font_color': '#667eea',
                'align': 'center',
                'valign': 'vcenter'
            }),
            'header': workbook.add_format({
                'bold': True,
                'bg_color': '#667eea',
                'font_color': 'white',
                'border': 1,
                'align': 'center',
                'valign': 'vcenter'
            }),
            'subheader': workbook.add_format({
                'bold': True,
                'font_size': 12,
                'font_color': '#667eea',
                'bottom': 2
            }),
            'cell': workbook.add_format({
                'border': 1,
                'align': 'left',
                'valign': 'vcenter'
            }),
            'cell_center': workbook.add_format({
                'border': 1,
                'align': 'center',
                'valign': 'vcenter'
            }),
            'number': workbook.add_format({
                'border': 1,
                'num_format': '0.0000',
                'align': 'right'
            }),
            'percent': workbook.add_format({
                'border': 1,
                'num_format': '0.0%',
                'align': 'right'
            }),
            'excellent': workbook.add_format({
                'border': 1,
                'bg_color': '#c6efce',
                'font_color': '#006100',
                'num_format': '0.0000',
                'align': 'right'
            }),
            'good': workbook.add_format({
                'border': 1,
                'bg_color': '#ffeb9c',
                'font_color': '#9c6500',
                'num_format': '0.0000',
                'align': 'right'
            }),
            'fair': workbook.add_format({
                'border': 1,
                'bg_color': '#ffc7ce',
                'font_color': '#9c0006',
                'num_format': '0.0000',
                'align': 'right'
            })
        }
    
    def export_full_report(self, filename: str) -> str:
        """
        Export complete formatted Excel report
        
        Args:
            filename: Output filename
            
        Returns:
            Filepath of saved file
        """
        self.workbook = xlsxwriter.Workbook(filename)
        self._create_formats(self.workbook)
        
        # Create all sheets
        self._create_summary_sheet()
        self._create_comparison_sheet()
        self._create_statistics_sheet()
        self._create_individual_sheets()
        self._create_distribution_frequency_sheet()
        
        self.workbook.close()
        return filename
    
    def _create_summary_sheet(self):
        """Create summary overview sheet"""
        worksheet = self.workbook.add_worksheet('Summary')
        
        # Title
        worksheet.merge_range('A1:K1', 'BATCH DISTRIBUTION ANALYSIS REPORT', self.formats['title'])
        worksheet.set_row(0, 25)
        
        # Metadata
        row = 2
        worksheet.write(row, 0, 'Generated:', self.formats['subheader'])
        worksheet.write(row, 1, datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
        row += 1
        worksheet.write(row, 0, 'Total Columns:', self.formats['subheader'])
        worksheet.write(row, 1, len(self.batch_results))
        row += 2
        
        # Headers
        headers = ['Column', 'Best Distribution', 'Category', 'Type', 'Fit Score', 
                  'Mean', 'Std Dev', 'Min', 'Max', 'Sample Size']
        
        for col, header in enumerate(headers):
            worksheet.write(row, col, header, self.formats['header'])
        
        # Data
        row += 1
        for col_name, result in self.batch_results.items():
            best = result['best']
            stats = result['statistics']
            score = result['score']
            
            # Score-based formatting
            if score >= 0.8:
                score_format = self.formats['excellent']
            elif score >= 0.6:
                score_format = self.formats['good']
            else:
                score_format = self.formats['fair']
            
            worksheet.write(row, 0, col_name, self.formats['cell'])
            worksheet.write(row, 1, best['name'], self.formats['cell'])
            worksheet.write(row, 2, best.get('category', 'Unknown'), self.formats['cell_center'])
            worksheet.write(row, 3, best['type'].title(), self.formats['cell_center'])
            worksheet.write(row, 4, score, score_format)
            worksheet.write(row, 5, stats['mean'], self.formats['number'])
            worksheet.write(row, 6, stats['std'], self.formats['number'])
            worksheet.write(row, 7, stats['min'], self.formats['number'])
            worksheet.write(row, 8, stats['max'], self.formats['number'])
            worksheet.write(row, 9, stats['n'], self.formats['cell_center'])
            
            row += 1
        
        # Column widths
        worksheet.set_column('A:A', 20)
        worksheet.set_column('B:B', 25)
        worksheet.set_column('C:D', 15)
        worksheet.set_column('E:I', 12)
        worksheet.set_column('J:J', 12)
    
    def _create_comparison_sheet(self):
        """Create detailed comparison sheet"""
        worksheet = self.workbook.add_worksheet('Comparison')
        
        # Title
        worksheet.merge_range('A1:H1', 'DISTRIBUTION COMPARISON', self.formats['title'])
        worksheet.set_row(0, 25)
        
        row = 3
        
        # Best fitting column
        best_col = max(self.batch_results.items(), key=lambda x: x[1]['score'])
        worksheet.write(row, 0, 'Best Fitting Column:', self.formats['subheader'])
        worksheet.write(row, 1, f"{best_col[0]} ({best_col[1]['best']['name']}, score: {best_col[1]['score']:.4f})")
        row += 1
        
        # Worst fitting column
        worst_col = min(self.batch_results.items(), key=lambda x: x[1]['score'])
        worksheet.write(row, 0, 'Worst Fitting Column:', self.formats['subheader'])
        worksheet.write(row, 1, f"{worst_col[0]} ({worst_col[1]['best']['name']}, score: {worst_col[1]['score']:.4f})")
        row += 1
        
        # Average score
        avg_score = np.mean([r['score'] for r in self.batch_results.values()])
        worksheet.write(row, 0, 'Average Fit Score:', self.formats['subheader'])
        worksheet.write(row, 1, f"{avg_score:.4f}")
        row += 3
        
        # Top 10 for each column comparison
        worksheet.write(row, 0, 'TOP 10 DISTRIBUTIONS PER COLUMN', self.formats['subheader'])
        row += 2
        
        # Get max number of results
        max_results = max(len(r['all_results']) for r in self.batch_results.values())
        max_results = min(max_results, 10)
        
        # Headers
        col_idx = 0
        for col_name in self.batch_results.keys():
            worksheet.write(row, col_idx, col_name, self.formats['header'])
            worksheet.write(row, col_idx + 1, 'Score', self.formats['header'])
            col_idx += 3
        
        row += 1
        
        # Data
        for rank in range(max_results):
            col_idx = 0
            for col_name, result in self.batch_results.items():
                all_results = result['all_results']
                
                if rank < len(all_results):
                    dist = all_results[rank]
                    worksheet.write(row, col_idx, dist['name'], self.formats['cell'])
                    worksheet.write(row, col_idx + 1, dist['score'], self.formats['number'])
                else:
                    worksheet.write(row, col_idx, '-', self.formats['cell'])
                    worksheet.write(row, col_idx + 1, '-', self.formats['cell'])
                
                col_idx += 3
            
            row += 1
        
        # Set column widths
        for i in range(0, len(self.batch_results) * 3, 3):
            worksheet.set_column(i, i, 25)
            worksheet.set_column(i + 1, i + 1, 10)
    
    def _create_statistics_sheet(self):
        """Create detailed statistics sheet"""
        worksheet = self.workbook.add_worksheet('Statistics')
        
        # Title
        worksheet.merge_range('A1:I1', 'STATISTICAL SUMMARY', self.formats['title'])
        worksheet.set_row(0, 25)
        
        # Headers
        row = 3
        headers = ['Column', 'Mean', 'Median', 'Std Dev', 'Min', 'Max', 
                  'Range', 'CV', 'Sample Size']
        
        for col, header in enumerate(headers):
            worksheet.write(row, col, header, self.formats['header'])
        
        # Data
        row += 1
        for col_name, result in self.batch_results.items():
            stats = result['statistics']
            
            worksheet.write(row, 0, col_name, self.formats['cell'])
            worksheet.write(row, 1, stats['mean'], self.formats['number'])
            worksheet.write(row, 2, stats['median'], self.formats['number'])
            worksheet.write(row, 3, stats['std'], self.formats['number'])
            worksheet.write(row, 4, stats['min'], self.formats['number'])
            worksheet.write(row, 5, stats['max'], self.formats['number'])
            worksheet.write(row, 6, stats['max'] - stats['min'], self.formats['number'])
            
            cv = stats['std'] / stats['mean'] if stats['mean'] != 0 else 0
            worksheet.write(row, 7, cv, self.formats['number'])
            worksheet.write(row, 8, stats['n'], self.formats['cell_center'])
            
            row += 1
        
        # Column widths
        worksheet.set_column('A:A', 20)
        worksheet.set_column('B:H', 12)
        worksheet.set_column('I:I', 12)
    
    def _create_individual_sheets(self):
        """Create individual sheet for each column"""
        for col_name, result in self.batch_results.items():
            # Clean sheet name (Excel limit: 31 chars)
            sheet_name = col_name[:27] + '...' if len(col_name) > 30 else col_name
            
            # Remove invalid characters
            invalid_chars = [':', '\\', '/', '?', '*', '[', ']']
            for char in invalid_chars:
                sheet_name = sheet_name.replace(char, '_')
            
            worksheet = self.workbook.add_worksheet(sheet_name)
            
            # Title
            worksheet.merge_range('A1:D1', f'COLUMN: {col_name}', self.formats['title'])
            worksheet.set_row(0, 25)
            
            row = 3
            
            # Best distribution
            best = result['best']
            worksheet.write(row, 0, 'Best Distribution:', self.formats['subheader'])
            worksheet.write(row, 1, best['name'])
            row += 1
            
            worksheet.write(row, 0, 'Fit Score:', self.formats['subheader'])
            worksheet.write(row, 1, f"{result['score']:.4f} ({result['score']*100:.1f}%)")
            row += 1
            
            worksheet.write(row, 0, 'Category:', self.formats['subheader'])
            worksheet.write(row, 1, best.get('category', 'Unknown'))
            row += 1
            
            worksheet.write(row, 0, 'Type:', self.formats['subheader'])
            worksheet.write(row, 1, best['type'].title())
            row += 3
            
            # Parameters
            worksheet.write(row, 0, 'FITTED PARAMETERS', self.formats['subheader'])
            row += 1
            
            for param_name, param_value in best['params'].items():
                worksheet.write(row, 0, f"{param_name}:", self.formats['cell'])
                if isinstance(param_value, float):
                    worksheet.write(row, 1, param_value, self.formats['number'])
                else:
                    worksheet.write(row, 1, str(param_value), self.formats['cell'])
                row += 1
            
            row += 2
            
            # Statistics
            worksheet.write(row, 0, 'DATA STATISTICS', self.formats['subheader'])
            row += 1
            
            stats = result['statistics']
            stat_items = [
                ('Mean', stats['mean']),
                ('Median', stats['median']),
                ('Std Dev', stats['std']),
                ('Min', stats['min']),
                ('Max', stats['max']),
                ('Sample Size', stats['n'])
            ]
            
            for stat_name, stat_value in stat_items:
                worksheet.write(row, 0, f"{stat_name}:", self.formats['cell'])
                if isinstance(stat_value, (int, float)) and stat_name != 'Sample Size':
                    worksheet.write(row, 1, stat_value, self.formats['number'])
                else:
                    worksheet.write(row, 1, stat_value, self.formats['cell'])
                row += 1
            
            row += 2
            
            # Top 10 distributions
            worksheet.write(row, 0, 'TOP 10 BEST FITTING DISTRIBUTIONS', self.formats['subheader'])
            row += 1
            
            worksheet.write(row, 0, 'Rank', self.formats['header'])
            worksheet.write(row, 1, 'Distribution', self.formats['header'])
            worksheet.write(row, 2, 'Category', self.formats['header'])
            worksheet.write(row, 3, 'Score', self.formats['header'])
            row += 1
            
            for i, dist in enumerate(result['all_results'][:10], 1):
                worksheet.write(row, 0, i, self.formats['cell_center'])
                worksheet.write(row, 1, dist['name'], self.formats['cell'])
                worksheet.write(row, 2, dist.get('category', 'N/A'), self.formats['cell_center'])
                worksheet.write(row, 3, dist['score'], self.formats['number'])
                row += 1
            
            # Column widths
            worksheet.set_column('A:A', 20)
            worksheet.set_column('B:B', 25)
            worksheet.set_column('C:C', 20)
            worksheet.set_column('D:D', 12)
    
    def _create_distribution_frequency_sheet(self):
        """Create distribution frequency analysis sheet"""
        worksheet = self.workbook.add_worksheet('Distribution Frequency')
        
        # Title
        worksheet.merge_range('A1:C1', 'DISTRIBUTION FREQUENCY ANALYSIS', self.formats['title'])
        worksheet.set_row(0, 25)
        
        # Count distributions
        dist_counts = {}
        for result in self.batch_results.values():
            dist_name = result['best']['name']
            dist_counts[dist_name] = dist_counts.get(dist_name, 0) + 1
        
        # Sort by frequency
        sorted_dists = sorted(dist_counts.items(), key=lambda x: x[1], reverse=True)
        
        row = 3
        worksheet.write(row, 0, 'Distribution', self.formats['header'])
        worksheet.write(row, 1, 'Count', self.formats['header'])
        worksheet.write(row, 2, 'Percentage', self.formats['header'])
        
        row += 1
        total_columns = len(self.batch_results)
        
        for dist_name, count in sorted_dists:
            percentage = count / total_columns
            
            worksheet.write(row, 0, dist_name, self.formats['cell'])
            worksheet.write(row, 1, count, self.formats['cell_center'])
            worksheet.write(row, 2, percentage, self.formats['percent'])
            row += 1
        
        # Column widths
        worksheet.set_column('A:A', 30)
        worksheet.set_column('B:B', 10)
        worksheet.set_column('C:C', 12)