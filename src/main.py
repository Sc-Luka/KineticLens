from evaluate import evaluation
from draw import draw

# Run evaluation and get all data
pred_h, pred_d, actual_h, actual_d, TEST_SAMPLES, loss, v0, theta, mass, wind = evaluation()

# Call the enhanced draw function
draw(pred_h, pred_d, actual_h, actual_d, TEST_SAMPLES, loss,
     v0_list=v0, theta_list=theta, mass_list=mass, wind_list=wind,
     )
