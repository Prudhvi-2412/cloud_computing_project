# Test Instance 1
echo "Testing Instance 1 (52.66.150.194):"
try {
    $response1 = curl http://52.66.150.194:5000/health
    echo "✅ INSTANCE 1 IS WORKING!"
    echo "Response: $response1"
} catch {
    echo "❌ Instance 1 not responding"
}

echo ""

# Test Instance 2
echo "Testing Instance 2 (35.154.174.76):"
try {
    $response2 = curl http://35.154.174.76:5000/health
    echo "✅ INSTANCE 2 IS WORKING!"
    echo "Response: $response2"
} catch {
    echo "❌ Instance 2 not responding"
}