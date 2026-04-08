"""
Business recommendations module for customer churn prediction.
Provides actionable recommendations based on churn predictions and model insights.
"""

import pandas as pd
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RecommendationEngine:
    """Generates business recommendations based on churn predictions."""
    
    def __init__(self):
        """Initialize the recommendation engine with predefined strategies."""
        # Define strategies based on customer characteristics
        self.strategies = {
            'high_value_at_risk': {
                'description': 'High CLV customer likely to churn',
                'actions': [
                    'Assign dedicated account manager',
                    'Offer personalized loyalty discount (10-15%)',
                    'Schedule proactive check-in call',
                    'Propose service upgrade or bundling'
                ]
            },
            'low_engagement': {
                'description': 'New customer with low engagement',
                'actions': [
                    'Provide onboarding training or tutorial',
                    'Create welcome package with best practices',
                    'Send personalized service recommendations',
                    'Schedule demo or walkthrough'
                ]
            },
            'price_sensitive': {
                'description': 'Customer sensitive to price increases',
                'actions': [
                    'Review pricing plan compatibility',
                    'Offer cost optimization suggestions',
                    'Provide contract incentive or discount',
                    'Explore lower-tier plans that still meet needs'
                ]
            },
            'moderate_risk': {
                'description': 'Medium-risk churn probability',
                'actions': [
                    'Send satisfaction survey',
                    'Provide service upgrade incentive',
                    'Highlight underutilized features',
                    'Share success stories from similar customers'
                ]
            },
            'stable': {
                'description': 'Low churn risk - loyal customer',
                'actions': [
                    'Implement loyalty rewards program',
                    'Invite to exclusive benefits program',
                    'Request referral opportunity',
                    'Use as testimonial or case study'
                ]
            }
        }
    
    def _segment_customer(self, customer_data, churn_prob):
        """
        Segment customer based on churn probability and characteristics.
        
        Args:
            customer_data (dict): Customer features
            churn_prob (float): Predicted churn probability (0-1)
            
        Returns:
            str: Customer segment
        """
        # High risk: churn probability > 0.6
        if churn_prob > 0.6:
            # Check if high value
            if 'CLV' in customer_data and customer_data['CLV'] > 1500:
                return 'high_value_at_risk'
            
            # Check if new with low engagement
            if 'tenure' in customer_data and customer_data['tenure'] < 6:
                if 'EngagementScore' in customer_data and customer_data['EngagementScore'] < 3:
                    return 'low_engagement'
            
            # Check for price sensitivity
            if 'TotalCharges' in customer_data and 'MonthlyCharges' in customer_data:
                if customer_data['MonthlyCharges'] > 80:
                    return 'price_sensitive'
        
        # Moderate risk: churn probability 0.3-0.6
        elif churn_prob > 0.3:
            return 'moderate_risk'
        
        # Low risk: churn probability < 0.3
        else:
            return 'stable'
    
    def get_recommendations(self, customer_data, churn_prob, churn_prediction):
        """
        Get personalized recommendations for a customer.
        
        Args:
            customer_data (dict): Customer features
            churn_prob (float): Predicted churn probability (0-1)
            churn_prediction (bool): Whether customer will churn
            
        Returns:
            dict: Recommendations and action items
        """
        segment = self._segment_customer(customer_data, churn_prob)
        strategy = self.strategies[segment]
        
        recommendations = {
            'segment': segment,
            'churn_probability': round(churn_prob, 4),
            'will_churn': churn_prediction,
            'segment_description': strategy['description'],
            'recommended_actions': strategy['actions'],
            'priority': 'HIGH' if churn_prob > 0.6 else ('MEDIUM' if churn_prob > 0.3 else 'LOW')
        }
        
        return recommendations
    
    def generate_customer_report(self, customer_id, customer_data, churn_prob, churn_prediction):
        """
        Generate a detailed customer retention report.
        
        Args:
            customer_id (str or int): Customer identifier
            customer_data (dict): Customer features
            churn_prob (float): Predicted churn probability
            churn_prediction (bool): Churn prediction
            
        Returns:
            dict: Comprehensive customer report
        """
        recommendations = self.get_recommendations(customer_data, churn_prob, churn_prediction)
        
        report = {
            'customer_id': customer_id,
            **recommendations,
            'customer_profile': {
                'tenure_months': customer_data.get('tenure', 'N/A'),
                'monthly_charges': customer_data.get('MonthlyCharges', 'N/A'),
                'total_charges': customer_data.get('TotalCharges', 'N/A'),
                'clv': round(customer_data.get('CLV', 0), 2),
                'engagement_score': customer_data.get('EngagementScore', 'N/A')
            }
        }
        
        return report


def get_batch_recommendations(predictions_df, customer_data_df):
    """
    Generate recommendations for a batch of customers.
    
    Args:
        predictions_df (pd.DataFrame): Predictions with columns:
            churn_prediction, churn_prob
        customer_data_df (pd.DataFrame): Customer features
        
    Returns:
        pd.DataFrame: Recommendations for all customers
    """
    engine = RecommendationEngine()
    recommendations = []
    
    for idx, pred_row in predictions_df.iterrows():
        customer_data = customer_data_df.iloc[idx].to_dict()
        
        rec = engine.get_recommendations(
            customer_data,
            pred_row['churn_prob'],
            bool(pred_row['churn_prediction'])
        )
        
        rec_flat = {
            'customer_index': idx,
            **rec,
            'segment': rec['segment'],
            'priority': rec['priority'],
            'churn_prob': rec['churn_probability']
        }
        
        recommendations.append(rec_flat)
    
    return pd.DataFrame(recommendations)


def print_customer_report(report):
    """
    Print a formatted customer retention report.
    
    Args:
        report (dict): Customer report from generate_customer_report()
    """
    print("\n" + "="*60)
    print(f"CUSTOMER RETENTION REPORT - ID: {report['customer_id']}")
    print("="*60)
    
    print(f"\nRisk Level: {report['priority']}")
    print(f"Churn Probability: {report['churn_probability']:.2%}")
    print(f"Predicted to Churn: {'Yes' if report['will_churn'] else 'No'}")
    
    print(f"\nSegment: {report['segment']}")
    print(f"Description: {report['segment_description']}")
    
    print(f"\nCustomer Profile:")
    profile = report['customer_profile']
    for key, value in profile.items():
        print(f"  {key}: {value}")
    
    print(f"\nRecommended Actions:")
    for i, action in enumerate(report['recommended_actions'], 1):
        print(f"  {i}. {action}")
    
    print("="*60 + "\n")


def print_batch_recommendations(recommendations_df, top_n=10):
    """
    Print top N high-risk customers and recommendations.
    
    Args:
        recommendations_df (pd.DataFrame): Batch recommendations
        top_n (int): Number of top customers to display
    """
    high_risk = recommendations_df[recommendations_df['priority'] == 'HIGH'].head(top_n)
    
    print("\n" + "="*60)
    print(f"TOP {min(top_n, len(high_risk))} HIGH-RISK CUSTOMERS FOR RETENTION")
    print("="*60)
    
    for idx, row in high_risk.iterrows():
        print(f"\nCustomer {idx}: {row['segment']}")
        print(f"  Churn Prob: {row['churn_prob']:.2%}")
        print(f"  CLV: ${row.get('customer_profile', {}).get('clv', 'N/A')}")
        print(f"  Top Action: {row['recommended_actions'][0]}")
    
    print("="*60 + "\n")
