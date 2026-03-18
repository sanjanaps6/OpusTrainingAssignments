from flask import Flask, render_template, request, jsonify
import pickle
import pandas as pd
import os

app = Flask(__name__)

# Load the saved model components
model_dir = 'models'
with open(os.path.join(model_dir, 'recommendation_model.pickle'), 'rb') as f:
    model = pickle.load(f)

# Extract model components
interaction_matrix = model['interaction_matrix']
product_similarity_df = model['product_similarity_matrix']
product_features = model['product_features']

def get_product_recommendations(customer_id, n_recommendations=5):
    """Generate product recommendations for a customer"""
    try:
        if customer_id not in interaction_matrix.index:
            return None
        
        customer_purchases = interaction_matrix.loc[customer_id]
        purchased_products = customer_purchases[customer_purchases > 0].index.tolist()
        
        if len(purchased_products) == 0:
            return None
        
        similar_products = {}
        for product in purchased_products:
            similarity_scores = product_similarity_df[product].sort_values(ascending=False)
            for similar_product, score in similarity_scores.items():
                if similar_product not in purchased_products and similar_product != product:
                    if similar_product not in similar_products:
                        similar_products[similar_product] = score
                    else:
                        similar_products[similar_product] = max(similar_products[similar_product], score)
        
        recommendations = sorted(similar_products.items(), key=lambda x: x[1], reverse=True)[:n_recommendations]
        return recommendations
    except Exception as e:
        return None

def get_customer_details(customer_id):
    """Get customer purchase history details"""
    try:
        if customer_id not in interaction_matrix.index:
            return None
        
        customer_purchases = interaction_matrix.loc[customer_id]
        purchased_products = customer_purchases[customer_purchases > 0].index.tolist()
        
        purchase_details = []
        for product in purchased_products[:10]:  # Top 10 products
            qty = int(customer_purchases[product])
            price_info = product_features[product_features['Description'] == product]
            if not price_info.empty:
                price = float(price_info['AvgPrice'].values[0])
                popularity = int(price_info['PopularityScore'].values[0])
                purchase_details.append({
                    'product': product,
                    'quantity': qty,
                    'price': round(price, 2),
                    'popularity': popularity
                })
        
        return purchase_details
    except Exception as e:
        return None

@app.route('/')
def home():
    """Home page"""
    return render_template('index.html')

@app.route('/api/model-info')
def model_info():
    """Get model information"""
    return jsonify({
        'model_type': model['model_type'],
        'total_customers': model['n_customers'],
        'total_products': model['n_products'],
        'creation_date': str(model['creation_date'])
    })

@app.route('/api/customers')
def get_customers():
    """Get list of all customer IDs"""
    customers = [float(cid) for cid in interaction_matrix.index.tolist()]
    return jsonify({'customers': customers[:100]})  # Return first 100 for dropdown

@app.route('/api/recommendations', methods=['POST'])
def get_recommendations():
    """Get recommendations for a customer"""
    data = request.get_json()
    customer_id = data.get('customer_id')
    n_recommendations = data.get('n_recommendations', 5)
    
    try:
        customer_id = float(customer_id)
    except:
        return jsonify({'error': 'Invalid customer ID'}), 400
    
    # Get recommendations
    recommendations = get_product_recommendations(customer_id, n_recommendations)
    if recommendations is None:
        return jsonify({'error': f'Customer {customer_id} not found or has no purchase history'}), 404
    
    # Get customer purchase history
    purchase_history = get_customer_details(customer_id)
    if purchase_history is None:
        return jsonify({'error': 'Could not retrieve purchase history'}), 404
    
    # Format recommendations
    rec_list = []
    for product, similarity in recommendations:
        price_info = product_features[product_features['Description'] == product]
        if not price_info.empty:
            price = float(price_info['AvgPrice'].values[0])
            popularity = int(price_info['PopularityScore'].values[0])
            rec_list.append({
                'product': product,
                'similarity_score': round(similarity, 4),
                'price': round(price, 2),
                'popularity': popularity
            })
    
    return jsonify({
        'customer_id': customer_id,
        'purchase_history': purchase_history,
        'recommendations': rec_list
    })

@app.route('/api/stats')
def get_stats():
    """Get model statistics"""
    return jsonify({
        'total_customers': model['n_customers'],
        'total_products': model['n_products'],
        'algorithm': 'Content-Based Recommendation',
        'similarity_metric': 'Cosine Similarity',
        'features': ['Popularity Score', 'Average Price', 'Total Revenue']
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
