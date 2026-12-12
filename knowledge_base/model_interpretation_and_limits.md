# How to read AgriSmart AI crop predictions

The crop model is trained to predict which crop was historically dominant by sown area in a district and
season, given district soil, elevation and season climate. The scores it returns are model scores from an
ensemble of decision trees. They are not calibrated probabilities and they are not guarantees.

Soil values never change between years for a district, so a randomly split evaluation lets a model
memorise districts and looks better than it really is. AgriSmart AI therefore holds out whole districts for
testing and uses grouped cross-validation. A harder leave-state-out test is also reported, and accuracy
drops markedly when the model must predict for states it has not seen.

The model cannot see prices, irrigation, seed availability, farmer preference, pests or farm-level soil tests.
Predictions should be treated as one input to a decision made with local agricultural advice.

District-level climate values are historical season averages from gridded reanalysis data. They are not a
live weather forecast and not a measurement at a farm plot.
