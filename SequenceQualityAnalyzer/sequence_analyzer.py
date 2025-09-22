import os
import Bio
from Bio import SeqIO
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path

class SequenceQualityAnalyzer:
    def __init__(self, file1, file2, base_path=None):
        """
        Initialize the analyzer with file paths and base directory
        
        Parameters:
        -----------
        file1 : str
            Name of the first FASTA file
        file2 : str
            Name of the second FASTA file
        base_path : str or Path, optional
            Base path to the resources directory
        """
        # Set up the file paths
        if base_path is None:
            # Default to a resources/seq_reads directory relative to the script
            self.base_path = Path(__file__).parent.parent / 'resources' / 'seq_reads'
        else:
            self.base_path = Path(base_path)

        # Ensure the directory exists
        if not self.base_path.exists():
            raise FileNotFoundError(f"Directory not found: {self.base_path}")

        # Set up full file paths
        self.file1_path = self.base_path / file1
        self.file2_path = self.base_path / file2

        # Validate file existence
        self._validate_files()

        # Process the data
        self.data1 = self.process_fasta(self.file1_path)  
        self.data2 = self.process_fasta(self.file2_path)  

    def _validate_files(self):
        """Validate that the input files exist"""
        if not self.file1_path.exists():
            raise FileNotFoundError(f"File not found: {self.file1_path}")
        if not self.file2_path.exists():
            raise FileNotFoundError(f"File not found: {self.file2_path}")

    def process_fasta(self, file_path):  
        """
        Process FASTA file and extract sequence information and calculate sanitized Q-scores
        
        Parameters:
        -----------
        file_path : Path
            Path to the FASTA file
            
        Returns:
        --------
        pandas.DataFrame
            DataFrame containing sequence metrics including sanitized Q-scores
        """
        def _extract_metadata(description):
            """Helper function to extract metadata from sequence description"""
            description_parts = description.split()
            metadata = {
                key_value.split("=")[0]: key_value.split("=")[1] 
                for key_value in description_parts 
                if "=" in key_value
            }
            return metadata

        try:
            sequences = []
            # First pass: collect all data
            for record in SeqIO.parse(str(file_path), "fasta"):
                metadata = _extract_metadata(record.description)
                q_score = int(metadata.get("q", 0))
                
                seq_length = len(record.seq)
                n_count = record.seq.count('N')

                sequences.append({
                    'length': seq_length,
                    'N_count': n_count,
                    'Q_score': q_score
                })
            
            if not sequences:
                raise ValueError(f"No sequences found in {file_path}")
            
            # Create DataFrame
            df = pd.DataFrame(sequences)
            
            # Calculate sanitized Q-scores (mean Q for each length)
            length_q_means = df.groupby('length')['Q_score'].mean()
            df['Q_score_sanitized'] = df['length'].map(length_q_means)
            
            return df
            
        except Exception as e:
            raise RuntimeError(f"Error processing {file_path}: {str(e)}")

    def get_quality_statistics(self):
        """
        Get quality statistics for both datasets
        
        Returns:
        --------
        dict
            Dictionary containing quality statistics for both datasets
        """
        stats = {
            'DS1': {
                'mean_q': self.data1['Q_score_sanitized'].mean(),
                'std_q': self.data1['Q_score_sanitized'].std(),
                'median_q': self.data1['Q_score_sanitized'].median(),
                'q_by_length': self.data1.groupby('length')['Q_score_sanitized'].mean().to_dict()
            },
            'DS2': {
                'mean_q': self.data2['Q_score_sanitized'].mean(),
                'std_q': self.data2['Q_score_sanitized'].std(),
                'median_q': self.data2['Q_score_sanitized'].median(),
                'q_by_length': self.data2.groupby('length')['Q_score_sanitized'].mean().to_dict()
            }
        }
        return stats

    def plot_quality_metrics(self, output_dir=None):
        """
        Create plots comparing length vs Q-score, length vs N-count, and Q-score vs N-count
        with error bars for sanitized Q-scores
        
        Parameters:
        -----------
        output_dir : str or Path, optional
            Directory to save the plot
        """
        fig, ((ax1_1, ax1_2, ax1),
             (ax2_1, ax2_2, ax2),
             (ax3_1, ax3_2, ax3)) = plt.subplots(3, 3, figsize=(15, 15))

        # Create mapping of metrics to rows of axes
        axes_rows = {
            'length': (ax1_1, ax1_2, ax1),
            'N_count': (ax2_1, ax2_2, ax2),
            'Q_score_sanitized': (ax3_1, ax3_2, ax3)
        }

        ax1_1.scatter(self.data2['length'], self.data2['Q_score'], 
                alpha=0.5, label='DS2', color='red')
        ax1_1.set_xlabel('Sequence Length')
        ax1_1.set_ylabel('Q-score (raw)')
        ax1_1.set_title('DS1: Raw Q-score vs Length')
        ax1_1.legend()

        ax1_2.scatter(self.data1['length'], self.data1['Q_score'], 
                alpha=0.5, label='DS1', color='blue')
        ax1_2.set_xlabel('Sequence Length')
        ax1_2.set_ylabel('Q-score (raw)')
        ax1_2.set_title('DS2: Raw Q-score vs Length')
        ax1_2.legend()

        ax1.scatter(self.data1['length'], self.data1['Q_score_sanitized'], 
                alpha=0.5, label='DS1', color='blue')
        ax1.scatter(self.data2['length'], self.data2['Q_score_sanitized'], 
                alpha=0.5, label='DS2', color='red')
        ax1.set_xlabel('Sequence Length')
        ax1.set_ylabel('Q-score (sanitized)')
        ax1.set_title('Sanitized Q-score vs Length')
        ax1.legend()

        # Length vs N-count
        ax2.scatter(self.data1['length'], self.data1['N_count'], 
                alpha=0.5, label='DS1', color='blue')
        ax2.scatter(self.data2['length'], self.data2['N_count'], 
                alpha=0.5, label='DS2', color='red')
        ax2.set_xlabel('Sequence Length')
        ax2.set_ylabel('N Count')
        ax2.set_title('N Count vs Length')
        ax2.legend()

        ax2_1.scatter(self.data1['length'], self.data1['N_count'], 
                alpha=0.5, label='DS1', color='blue')
        ax2_1.set_xlabel('Sequence Length')
        ax2_1.set_ylabel('N Count')
        ax2_1.set_title('DS1: N Count vs Length')
        ax2_1.legend()

        ax2_2.scatter(self.data2['length'], self.data2['N_count'], 
                alpha=0.5, label='DS2', color='red')
        ax2_2.set_xlabel('Sequence Length')
        ax2_2.set_ylabel('N Count')
        ax2_2.set_title('DS2: N Count vs Length')
        ax2_2.legend()

        # Q-score vs N-count
        ax3_1.scatter(self.data1['Q_score'], self.data1['N_count'], 
                alpha=0.5, label='DS1', color='blue')
        ax3_1.set_xlabel('Q-score')
        ax3_1.set_ylabel('N Count')
        ax3_1.set_title('DS1: N Count vs Q-score')
        ax3_1.legend()

        ax3_2.scatter(self.data2['Q_score'], self.data2['N_count'], 
                alpha=0.5, label='DS2', color='red')
        ax3_2.set_xlabel('Q-score')
        ax3_2.set_ylabel('N Count')
        ax3_2.set_title('DS2: N Count vs Q-score')
        ax3_2.legend()

        ax3.scatter(self.data1['Q_score'], self.data1['N_count'], 
                alpha=0.5, label='DS1', color='blue')
        ax3.scatter(self.data2['Q_score'], self.data2['N_count'], 
                alpha=0.5, label='DS2', color='red')
        ax3.set_xlabel('Q-score')
        ax3.set_ylabel('N Count')
        ax3.set_title('N Count vs Q-score')
        ax3.legend()

        plt.tight_layout()
        
        if output_dir:
            output_path = Path(output_dir) / 'quality_metrics.png'
            plt.savefig(output_path)
        else:
            plt.show()

    def create_heatmap(self, output_dir=None):
        """
        Create a heatmap comparing the two datasets
        
        Parameters:
        -----------
        output_dir : str or Path, optional
            Directory to save the plot
        """
        # Select relevant columns for correlation
        columns_to_correlate = ['length', 'N_count', 'Q_score']
        
        corr_matrix1 = self.data1[columns_to_correlate].corr()
        corr_matrix2 = self.data2[columns_to_correlate].corr()

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # Plot heatmaps
        sns.heatmap(corr_matrix1, annot=True, cmap='coolwarm', ax=ax1, vmin=-1, vmax=1)
        ax1.set_title('Dataset 1 Correlations')

        sns.heatmap(corr_matrix2, annot=True, cmap='coolwarm', ax=ax2, vmin=-1, vmax=1)
        ax2.set_title('Dataset 2 Correlations')
    
        plt.tight_layout()
        
        if output_dir:
            output_path = Path(output_dir) / 'heatmap_comparison_separate_datasets.png'
            plt.savefig(output_path)
        else:
            plt.show()

    def create_heatmap_between_datasets(self, output_dir=None):
        """
        Create heatmaps comparing the same metrics between datasets
        
        Parameters:
        -----------
        output_dir : str or Path, optional
            Directory to save the plots
        """
        metrics = {
            'length': ('Sequence Length', self.data1['length'], self.data2['length']),
            'N_count': ('N Count', self.data1['N_count'], self.data2['N_count']),
            'Q_score_sanitized': ('Q Score', self.data1['Q_score_sanitized'], self.data2['Q_score_sanitized'])
        }
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        for idx, (metric, (title, ds1_data, ds2_data)) in enumerate(metrics.items()):
            # Create 2D histogram
            hist2d, x_edges, y_edges = np.histogram2d(
                ds1_data, 
                ds2_data,
                bins=50,
                density=True
            )
            
            # Create heatmap
            im = axes[idx].imshow(
                hist2d.T,
                origin='lower',
                aspect='auto',
                extent=[x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]],
                cmap='viridis'
            )
            
            # Add colorbar
            plt.colorbar(im, ax=axes[idx])
            
            # Add labels and title
            axes[idx].set_xlabel(f'Dataset 1 {title}')
            axes[idx].set_ylabel(f'Dataset 2 {title}')
            axes[idx].set_title(f'{title} Comparison')
            
            # Add correlation coefficient
            corr = np.corrcoef(ds1_data, ds2_data)[0, 1]
            axes[idx].text(
                0.05, 0.95,
                f'Correlation: {corr:.2f}',
                transform=axes[idx].transAxes,
                bbox=dict(facecolor='white', alpha=0.8)
            )
            
            # Add identity line
            min_val = min(ds1_data.min(), ds2_data.min())
            max_val = max(ds1_data.max(), ds2_data.max())
            axes[idx].plot([min_val, max_val], [min_val, max_val], 
                        'r--', alpha=0.5, label='y=x')
            axes[idx].legend()

        plt.tight_layout()
        
        if output_dir:
            output_path = Path(output_dir) / 'dataset_comparison_heatmaps.png'
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        # Create individual plots with more details
        for metric, (title, ds1_data, ds2_data) in metrics.items():
            plt.figure(figsize=(8, 8))
            
            # Create 2D histogram with more bins for detailed view
            hist2d, x_edges, y_edges = np.histogram2d(
                ds1_data, 
                ds2_data,
                bins=75,
                density=True
            )
            
            # Create heatmap
            im = plt.imshow(
                hist2d.T,
                origin='lower',
                aspect='auto',
                extent=[x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]],
                cmap='viridis'
            )

            plt.colorbar(im, label='Density')
            
            # Add labels and title
            plt.xlabel(f'Dataset 1 {title}')
            plt.ylabel(f'Dataset 2 {title}')
            plt.title(f'{title} Comparison Between Datasets')
            
            # Add correlation coefficient
            corr = np.corrcoef(ds1_data, ds2_data)[0, 1]
            plt.text(
                0.05, 0.95,
                f'Correlation: {corr:.2f}',
                transform=plt.gca().transAxes,
                bbox=dict(facecolor='white', alpha=0.8)
            )
            
            # Add identity line
            min_val = min(ds1_data.min(), ds2_data.min())
            max_val = max(ds1_data.max(), ds2_data.max())
            plt.plot([min_val, max_val], [min_val, max_val], 
                    'r--', alpha=0.5, label='y=x')
            
            # Add statistical annotations
            stats_text = (
                f'DS1 mean: {ds1_data.mean():.2f}\n'
                f'DS2 mean: {ds2_data.mean():.2f}\n'
                f'DS1 std: {ds1_data.std():.2f}\n'
                f'DS2 std: {ds2_data.std():.2f}'
            )
            plt.text(
                0.95, 0.05,
                stats_text,
                transform=plt.gca().transAxes,
                bbox=dict(facecolor='white', alpha=0.8),
                ha='right',
                va='bottom'
            )
            
            plt.legend()
            
            plt.grid(True, alpha=0.3)
            
            if output_dir:
                output_path = Path(output_dir) / f'dataset_comparison_{metric}.png'
                plt.savefig(output_path, dpi=300, bbox_inches='tight')
            else:
                plt.show()
            
            plt.close()

    def generate_summary_statistics(self, output_file=None):
        """
        Generate summary statistics for both datasets
        
        Parameters:
        -----------
        output_file : str or Path, optional
            File path to save the summary statistics
        """
        def get_dataset_stats(data):
            return {
                'Length': {
                    'mean': data['length'].mean(),
                    'std': data['length'].std(),
                    'min': data['length'].min(),
                    'max': data['length'].max()
                },
                'Q-score': {
                    'mean': data['Q_score'].mean(),
                    'std': data['Q_score'].std(),
                    'min': data['Q_score'].min(),
                    'max': data['Q_score'].max()
                },
                'N-count': {
                    'mean': data['N_count'].mean(),
                    'std': data['N_count'].std(),
                    'min': data['N_count'].min(),
                    'max': data['N_count'].max()
                }
            }

        stats = {
            'Dataset 1': get_dataset_stats(self.data1),
            'Dataset 2': get_dataset_stats(self.data2)
        }

        # Format the output
        output_text = []
        for dataset_name, dataset_stats in stats.items():
            output_text.append(f"\n{dataset_name} Statistics:")
            for metric, values in dataset_stats.items():
                output_text.append(f"\n{metric}:")
                for stat_name, value in values.items():
                    output_text.append(f"  {stat_name}: {value:.2f}")

        output_text = '\n'.join(output_text)

        if output_file:
            with open(output_file, 'w') as f:
                f.write(output_text)
        else:
            print(output_text)

def main():
    # Set up output directory for results
    output_dir = Path('results')
    output_dir.mkdir(exist_ok=True)

    try:
        # Initialize the analyzer with two FASTA files
        analyzer = SequenceQualityAnalyzer(
            "DS1.fasta",
            "DS2.fasta",
            base_path="resources/seq_reads"
        )
        
        # Generate and save all analyses
        print("Generating quality metrics plots...")
        analyzer.plot_quality_metrics(output_dir)
        
        print("Generating heatmap comparison inside datasets...")
        analyzer.create_heatmap(output_dir)
        
        print("Generating heatmap comparison between datasets...")
        analyzer.create_heatmap_between_datasets(output_dir)

        print("Generating summary statistics...")
        analyzer.generate_summary_statistics(output_dir / 'summary_statistics.txt')
        
        print(f"Analysis complete. Results saved in {output_dir}")
        
    except Exception as e:
        print(f"Error during analysis: {str(e)}")
        raise

if __name__ == "__main__":
    main()