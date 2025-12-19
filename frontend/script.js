const API_URL = 'http://localhost:5000';

// ============ SLIDER VALUE UPDATES ============
document.getElementById('speedSlider').addEventListener('input', (e) => {
    document.getElementById('speedValue').textContent = e.target.value;
});

document.getElementById('safetySlider').addEventListener('input', (e) => {
    document.getElementById('safetyValue').textContent = e.target.value;
});

document.getElementById('fuelSlider').addEventListener('input', (e) => {
    document.getElementById('fuelValue').textContent = e.target.value;
});

document.getElementById('comfortSlider').addEventListener('input', (e) => {
    document.getElementById('comfortValue').textContent = e.target.value;
});

document.getElementById('priceSlider').addEventListener('input', (e) => {
    document.getElementById('priceValue').textContent = e.target.value;
});

// ============ PRICE RANGE UPDATES ============
function updatePriceDisplay() {
    const minPrice = parseInt(document.getElementById('minPrice').value) || 0;
    const maxPrice = parseInt(document.getElementById('maxPrice').value) || 100000;
    document.getElementById('priceRangeDisplay').textContent = 
        `Budget: $${minPrice.toLocaleString()} - $${maxPrice.toLocaleString()}`;
}

document.getElementById('minPrice').addEventListener('input', updatePriceDisplay);
document.getElementById('maxPrice').addEventListener('input', updatePriceDisplay);

// ============ PRICE PRESET BUTTONS ============
document.querySelectorAll('.preset-btn').forEach(btn => {
    btn.addEventListener('click', (e) => {
        const minPrice = parseInt(e.target.getAttribute('data-min'));
        const maxPrice = parseInt(e.target.getAttribute('data-max'));
        
        document.getElementById('minPrice').value = minPrice;
        document.getElementById('maxPrice').value = maxPrice;
        updatePriceDisplay();
        
        // Visual feedback
        document.querySelectorAll('.preset-btn').forEach(b => b.style.background = 'white');
        e.target.style.background = '#667eea';
        e.target.style.color = 'white';
    });
});

// ============ MAIN RECOMMENDATION FUNCTION ============
document.getElementById('recommendBtn').addEventListener('click', async () => {
    // Show loading spinner
    document.getElementById('loadingSpinner').style.display = 'block';
    document.getElementById('resultsSection').style.display = 'none';

    // Gather user inputs
    const preferences = {
        fuel_type: document.getElementById('fuelType').value,
        transmission: document.getElementById('transmission').value,
        vehicle_size: document.getElementById('vehicleSize').value,
        min_price: parseInt(document.getElementById('minPrice').value) || 0,
        max_price: parseInt(document.getElementById('maxPrice').value) || 200000,
        speed_importance: parseInt(document.getElementById('speedSlider').value) / 100,
        safety_importance: parseInt(document.getElementById('safetySlider').value) / 100,
        fuel_importance: parseInt(document.getElementById('fuelSlider').value) / 100,
        comfort_importance: parseInt(document.getElementById('comfortSlider').value) / 100,
        price_importance: parseInt(document.getElementById('priceSlider').value) / 100
    };

    console.log('Sending preferences:', preferences);

    try {
        // Call API
        const response = await fetch(`${API_URL}/recommend`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(preferences)
        });

        const data = await response.json();
        console.log('Received data:', data);

        if (data.success) {
            displayResults(data.recommendations, data.total_matches);
        } else {
            alert('No cars found matching your criteria. Try adjusting filters.');
        }
    } catch (error) {
        console.error('Error:', error);
        alert('Failed to connect to server. Make sure backend is running on port 5000.');
    } finally {
        document.getElementById('loadingSpinner').style.display = 'none';
    }
});

// ============ DISPLAY RESULTS ============
function displayResults(cars, totalMatches) {
    const cardsContainer = document.getElementById('carCards');
    const resultsInfo = document.getElementById('resultsInfo');
    
    cardsContainer.innerHTML = '';
    
    // Show info about matches
    resultsInfo.innerHTML = `Found ${totalMatches} cars matching your criteria. Showing top ${cars.length} recommendations.`;

    cars.forEach((car, index) => {
        const card = document.createElement('div');
        card.className = 'car-card';
        
        // Highlight best value
        if (index === 0) {
            card.classList.add('best-value');
        }
        
        card.innerHTML = `
            <h3>${index + 1}. ${car.make} ${car.model}</h3>
            <p class="price">$${car.price.toLocaleString()}</p>
            <span class="badge">${car.predicted_usage}</span>
            <span class="badge">${car.cluster}</span>
            
            <div class="score-bar">
                <label>Performance: ${car.performance_score}%</label>
                <div class="score-bar-fill">
                    <div style="width: ${car.performance_score}%"></div>
                </div>
            </div>

            <div class="score-bar">
                <label>Comfort: ${car.comfort_score}%</label>
                <div class="score-bar-fill">
                    <div style="width: ${car.comfort_score}%"></div>
                </div>
            </div>

            <div class="score-bar">
                <label>Efficiency: ${car.efficiency_score}%</label>
                <div class="score-bar-fill">
                    <div style="width: ${car.efficiency_score}%"></div>
                </div>
            </div>

            <div class="score-bar">
                <label>Value Score: ${car.value_score}%</label>
                <div class="score-bar-fill">
                    <div style="width: ${car.value_score}%"></div>
                </div>
            </div>

            <div class="score-bar">
                <label><strong>Final Score: ${car.final_score}%</strong></label>
                <div class="score-bar-fill">
                    <div style="width: ${car.final_score}%; background: linear-gradient(90deg, #ffd700 0%, #ffed4e 100%);"></div>
                </div>
            </div>

            <p style="margin-top: 15px; font-size: 0.9em; color: #666;">
                ${car.hp} HP | ${car.mpg_highway} MPG (Hwy) | ${car.year}
            </p>
        `;
        cardsContainer.appendChild(card);
    });

    // Create charts
    createBarChart(cars);
    createRadarChart(cars[0]);

    document.getElementById('resultsSection').style.display = 'block';
    document.getElementById('resultsSection').scrollIntoView({ behavior: 'smooth' });
}

// ============ BAR CHART ============
function createBarChart(cars) {
    const ctx = document.getElementById('barChart').getContext('2d');
    
    // Destroy existing chart if any
    if (window.barChartInstance) {
        window.barChartInstance.destroy();
    }

    window.barChartInstance = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: cars.map(car => `${car.make} ${car.model}`),
            datasets: [{
                label: 'Final Score',
                data: cars.map(car => car.final_score),
                backgroundColor: [
                    'rgba(255, 215, 0, 0.8)',
                    'rgba(102, 126, 234, 0.8)',
                    'rgba(118, 75, 162, 0.8)'
                ],
                borderColor: [
                    'rgba(255, 215, 0, 1)',
                    'rgba(102, 126, 234, 1)',
                    'rgba(118, 75, 162, 1)'
                ],
                borderWidth: 2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            scales: {
                y: {
                    beginAtZero: true,
                    max: 100,
                    ticks: {
                        callback: function(value) {
                            return value + '%';
                        }
                    }
                }
            },
            plugins: {
                legend: {
                    display: false
                },
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            return 'Score: ' + context.parsed.y.toFixed(2) + '%';
                        }
                    }
                }
            }
        }
    });
}

// ============ RADAR CHART ============
function createRadarChart(car) {
    const ctx = document.getElementById('radarChart').getContext('2d');
    
    // Destroy existing chart if any
    if (window.radarChartInstance) {
        window.radarChartInstance.destroy();
    }

    window.radarChartInstance = new Chart(ctx, {
        type: 'radar',
        data: {
            labels: ['Performance', 'Comfort', 'Efficiency', 'Value'],
            datasets: [{
                label: `${car.make} ${car.model}`,
                data: [
                    car.performance_score,
                    car.comfort_score,
                    car.efficiency_score,
                    car.value_score
                ],
                fill: true,
                backgroundColor: 'rgba(102, 126, 234, 0.2)',
                borderColor: 'rgba(102, 126, 234, 1)',
                pointBackgroundColor: 'rgba(102, 126, 234, 1)',
                pointBorderColor: '#fff',
                pointHoverBackgroundColor: '#fff',
                pointHoverBorderColor: 'rgba(102, 126, 234, 1)',
                pointRadius: 5,
                pointHoverRadius: 7
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            scales: {
                r: {
                    beginAtZero: true,
                    max: 100,
                    ticks: {
                        stepSize: 20,
                        callback: function(value) {
                            return value + '%';
                        }
                    }
                }
            },
            plugins: {
                legend: {
                    position: 'top'
                },
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            return context.dataset.label + ': ' + context.parsed.r.toFixed(2) + '%';
                        }
                    }
                }
            }
        }
    });
}

// Initialize price display on load
updatePriceDisplay();