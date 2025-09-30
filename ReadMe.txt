create_EchoNetDynamic_nifti.py: Created the annotations and original frames as nifty files from the Echonet-Dynamics dataset.


unet_encoder_decoder.py: Contains the UNet class.


training.py: trains and validated model using tensorboard, remember to change out_path variable to the folder path you want to save the model state dicts. Use train_model() function to train model with specific hyperparameters. Ignore the train_model varable or just keep it as False.


training_with_wandb.py: trains and validated model using weights and biases.


testing.py: test all the different models using the test_seg() function.