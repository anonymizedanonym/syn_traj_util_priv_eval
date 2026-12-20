import argparse
import logging
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from keras.preprocessing.sequence import pad_sequences

project_root = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root))


from exgan.exGAN_module import exGAN
from exgan.model import LSTM_Traj_exGAN

config = tf.ConfigProto()
config.gpu_options.allow_growth = True
session = tf.Session(config=config)
tf.keras.backend.set_session(session)


logging.getLogger("tensorflow").setLevel(logging.ERROR)


def scale(df_origin, GAN):
    df = df_origin.copy()
    lat_centroid = GAN.lat_centroid
    lon_centroid = GAN.lon_centroid

    df["lat"] = df["lat"].apply(lambda x: x - lat_centroid)
    df["lon"] = df["lon"].apply(lambda x: x - lon_centroid)
    return df


def unscale(df, GAN):
    df_unscaled = df.copy()
    df_unscaled["lat"] = df_unscaled["lat"] + GAN.lat_centroid
    df_unscaled["lon"] = df_unscaled["lon"] + GAN.lon_centroid
    return df_unscaled


def data_conversion(df, tid_col, test=False):
    """Converts input panda dataframe to one-hot-encoded Numpy array (locations are still in float)."""

    x = [[] for i in ["lat_lon", "day", "hour", "category", "mask", "tid", "count"]]
    for tid in df[tid_col].unique():
        traj = df.loc[df[tid_col].isin([tid])]
        features = np.transpose(
            traj.loc[:, ["lat", "lon", "day", "hour", "category"]].values
        )
        loc_list = []
        for i in range(len(traj)):
            lat = traj["lat"].values[i]
            lon = traj["lon"].values[i]
            loc_list.append(np.array([lat, lon], dtype=np.float64))
        x[0].append(loc_list)
        x[1].append(np.eye(7)[features[2].astype(np.int32)])
        x[2].append(np.eye(24)[features[3].astype(np.int32)])
        x[3].append(np.eye(10)[features[4].astype(np.int32)])
        x[4].append(np.ones(shape=(features[0].shape[0], 1)))  # mask

        if test:
            x[5].append(tid)
            x[6].append(traj.tid.count())

    converted_data = np.array([np.array(f, dtype=object) for f in x])
    return converted_data


def data_deconversion(x_test, x_prediction, df_test, max_length):
    """
    Converts one-hot-encoded Numpy array prediction (locations are still in float) to pd dataframe.

    x_test: original test set
    x_prediction: analog synthetic set

    """
    traj_attr_concat_list = []
    for attributes in x_prediction:
        traj_attr_list = []
        idx = 0
        for row in attributes:
            if row.shape == (max_length, 2):  # If we have lat , lon
                traj_attr_list.append(row[max_length - x_test[6][idx][0] :])
            else:
                traj_attr_list.append(
                    np.argmax(row[max_length - x_test[6][idx][0] :], axis=1).reshape(
                        x_test[6][idx][0], 1
                    )
                )
            idx += 1
        traj_attr_concat = np.concatenate(traj_attr_list)
        traj_attr_concat_list.append(traj_attr_concat)
    traj_data = np.concatenate(traj_attr_concat_list, axis=1)

    label = np.array(df_test["label"]).reshape(-1, 1)
    tid = np.array(df_test["tid"]).reshape(-1, 1)
    traj_data = np.concatenate([label, tid, traj_data], axis=1)
    df_traj_fin = pd.DataFrame(traj_data)

    df_traj_fin.columns = [
        "label",
        "tid",
        "lat",
        "lon",
        "day",
        "hour",
        "category",
        "mask",
        "cond",
    ]

    del df_traj_fin["mask"]

    df_traj_fin["tid"] = df_traj_fin["tid"].astype(np.int32)
    df_traj_fin["day"] = df_traj_fin["day"].astype(np.int32)
    df_traj_fin["hour"] = df_traj_fin["hour"].astype(np.int32)
    df_traj_fin["category"] = df_traj_fin["category"].astype(np.int32)
    df_traj_fin["label"] = df_traj_fin["label"].astype(np.int32)
    df_traj_fin["cond"] = df_traj_fin["cond"].astype(np.int32)

    return df_traj_fin


def synthesize(df, GAN, cond, seed):
    exGAN_utils = exGAN()

    df_scaled = scale(df, GAN)

    x_test = data_conversion(df_scaled, "tid", test=True)
    x_test = [
        x_test[0],
        x_test[1],
        x_test[2],
        x_test[3],
        x_test[4],
        x_test[5].reshape(-1, 1),
        x_test[6].reshape(-1, 1),
    ]
    X_test = [
        pad_sequences(f, GAN.max_length, padding="pre", dtype="float64")
        for f in x_test[:5]
    ]

    # exGAN module
    category_index = exGAN_utils.average_value_by_category(X_test, mask=X_test[4])
    new_latlon, new_day, new_hour = exGAN_utils.conditional_label(
        X_test, X_test[3], category_index, X_test[4], cond=cond
    )
    for i, var in enumerate([new_latlon, new_day, new_hour]):
        X_test[i] = pad_sequences(var, GAN.max_length, padding="pre", dtype="float64")

    except_label_cond = np.zeros((X_test[0].shape[0], GAN.vocab_size["category"]))
    except_label_cond[:, cond] = 1
    except_label_seq = np.repeat(
        except_label_cond[:, np.newaxis, :], GAN.max_length, axis=1
    )
    X_test.append(except_label_seq.astype(np.float32))

    num_traj = X_test[0].shape[0]

    noise = np.random.RandomState(seed).normal(0, 1, (num_traj, 100))
    X_test.append(noise)

    prediction = GAN.generator.predict(X_test)

    # Reverse One-Hot encoding
    df_syn = data_deconversion(x_test, prediction, df_scaled, GAN.max_length)

    df_syn = unscale(df_syn, GAN)
    return df_syn


def train_split(args):
    SEED = args.seed
    os.environ["PYTHONHASHSEED"] = str(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    tf.compat.v1.set_random_seed(SEED)
    print(
        "------------------------------- SPLIT in the GLOBAL dataset ---------------------------------------------------------------"
    )
    data_path = project_root / args.dataset_path

    latlon_path = data_path / "latlon.csv"
    os.makedirs(data_path / f"exGAN_{SEED}", exist_ok=True)
    full_dataset = pd.read_csv(latlon_path)
    print(
        f"num users in the full dataset: {full_dataset['label'].nunique()} and total num of trajectories: {full_dataset['tid'].nunique()}"
    )

    split_cat = "tid"
    ids = full_dataset[split_cat].unique()
    np.random.shuffle(ids)
    split = int(len(ids) * 0.5)
    df_target, df_aux = (
        full_dataset[full_dataset[split_cat].isin(ids[:split])],
        full_dataset[full_dataset[split_cat].isin(ids[split:])],
    )

    print(
        f"num users in the dataset target: {df_target['label'].nunique()} and total num of trajectories in it: {df_target['tid'].nunique()}"
    )
    print(
        f"num users in the dataset auxiliary: {df_aux['label'].nunique()} and total num of trajectories in it: {df_aux['tid'].nunique()}"
    )

    print(
        "------------------------------- SPLITS in the TARGET dataset ---------------------------------------------------------------"
    )

    ids = df_target[split_cat].unique()
    np.random.shuffle(ids)
    split1 = int(len(ids) * 0.7)
    split2 = int(len(ids) * 0.90)
    df_target_train, Q_target_gen, Q_target_test = (
        df_target[df_target[split_cat].isin(ids[:split1])],
        df_target[df_target[split_cat].isin(ids[split1:split2])],
        df_target[df_target[split_cat].isin(ids[split2:])],
    )

    print(
        f"num users in D target Train: {df_target_train['label'].nunique()} and total num of trajectories in it: {df_target_train['tid'].nunique()}"
    )
    print(
        f"num users in Q target for synthetization: {Q_target_gen['label'].nunique()} and total num of trajectories in it: {Q_target_gen['tid'].nunique()}"
    )
    print(
        f"num users in Q target for tests: {Q_target_test['label'].nunique()} and total num of trajectories in it: {Q_target_test['tid'].nunique()}"
    )

    print(
        "------------------------------- SPLITS in the AUXILIARY dataset ---------------------------------------------------------------"
    )

    ids = df_aux[split_cat].unique()
    np.random.shuffle(ids)
    split1 = int(len(ids) * 0.7)
    split2 = int(len(ids) * 0.90)
    df_aux_train, Q_aux_gen, Q_aux_test = (
        df_aux[df_aux[split_cat].isin(ids[:split1])],
        df_aux[df_aux[split_cat].isin(ids[split1:split2])],
        df_aux[df_aux[split_cat].isin(ids[split2:])],
    )

    print(
        f"num users in D aux Train: {df_aux_train['label'].nunique()} and total num of trajectories in it: {df_aux_train['tid'].nunique()}"
    )
    print(
        f"num users in Q aux for synthetization: {Q_aux_gen['label'].nunique()} and total num of trajectories in it: {Q_aux_gen['tid'].nunique()}"
    )
    print(
        f"num users in Q aux for tests: {Q_aux_test['label'].nunique()} and total num of trajectories in it: {Q_aux_test['tid'].nunique()}"
    )

    df_aux_train.to_csv(data_path / f"exGAN_{SEED}/aux_train.csv", index=False)
    Q_aux_gen.to_csv(data_path / f"exGAN_{SEED}/Q_aux_gen.csv", index=False)
    Q_aux_test.to_csv(data_path / f"exGAN_{SEED}/Q_aux_test.csv", index=False)
    Q_target_gen.to_csv(data_path / f"exGAN_{SEED}/Q_target_gen.csv", index=False)
    Q_target_test.to_csv(data_path / f"exGAN_{SEED}/Q_target_test.csv", index=False)

    # train

    latent_dim = 100
    max_length = 144

    GAN_PATH = project_root / f"./training_params/{args.dataset}/exGAN_{SEED}"
    os.makedirs(GAN_PATH, exist_ok=True)
    keys = ["lat_lon", "day", "hour", "category", "mask", "except_label"]
    vocab_size = {
        "lat_lon": 2,
        "day": 7,
        "hour": 24,
        "category": 10,
        "mask": 1,
        "except_label": 10,
    }

    n_epochs = 2000
    n_batch_size = 128
    n_sample_interval = 100

    lat_centroid_aux = df_aux_train["lat"].sum() / len(df_aux_train)
    lon_centroid_aux = df_aux_train["lon"].sum() / len(df_aux_train)

    scale_factor_aux = max(
        max(
            abs(df_aux_train["lat"].max() - lat_centroid_aux),
            abs(df_aux_train["lat"].min() - lat_centroid_aux),
        ),
        max(
            abs(df_aux_train["lon"].max() - lon_centroid_aux),
            abs(df_aux_train["lon"].min() - lon_centroid_aux),
        ),
    )
    cond = 1

    gan_aux = LSTM_Traj_exGAN(
        latent_dim,
        keys,
        vocab_size,
        max_length,
        lat_centroid_aux,
        lon_centroid_aux,
        scale_factor_aux,
        SEED,
        all_params_path=GAN_PATH,
    )
    gan_aux_path = (
        f"{GAN_PATH}\training_params\\G_model_" + str(n_epochs) + "_paper_auxiliary.h5"
    )

    df_aux_train_normalized = df_aux_train.copy()
    df_aux_train_normalized["lat"] = df_aux_train_normalized["lat"].apply(
        lambda x: x - lat_centroid_aux
    )
    df_aux_train_normalized["lon"] = df_aux_train_normalized["lon"].apply(
        lambda x: x - lon_centroid_aux
    )
    gan_aux.train(
        train=df_aux_train_normalized,
        epochs=n_epochs,
        batch_size=n_batch_size,
        sample_interval=n_sample_interval,
        adding="paper_auxiliary",
    )
    df_syn_aux = synthesize(Q_aux_gen, gan_aux, cond, SEED)
    df_syn_aux.to_csv(data_path / f"exGAN_{SEED}/syn_aux.csv", index=False)

    lat_centroid_target = df_target_train["lat"].sum() / len(df_target_train)
    lon_centroid_target = df_target_train["lon"].sum() / len(df_target_train)

    scale_factor_target = max(
        max(
            abs(df_target_train["lat"].max() - lat_centroid_target),
            abs(df_target_train["lat"].min() - lat_centroid_target),
        ),
        max(
            abs(df_target_train["lon"].max() - lon_centroid_target),
            abs(df_target_train["lon"].min() - lon_centroid_target),
        ),
    )

    gan_target = LSTM_Traj_exGAN(
        latent_dim,
        keys,
        vocab_size,
        max_length,
        lat_centroid_target,
        lon_centroid_target,
        scale_factor_target,
        SEED,
        all_params_path=GAN_PATH,
    )

    gan_target_path = (
        f"{GAN_PATH}\training_params\\G_model_" + str(n_epochs) + "_paper_target.h5"
    )

    df_target_train_normalized = df_target_train.copy()
    df_target_train_normalized["lat"] = df_target_train_normalized["lat"].apply(
        lambda x: x - lat_centroid_target
    )
    df_target_train_normalized["lon"] = df_target_train_normalized["lon"].apply(
        lambda x: x - lon_centroid_target
    )
    gan_target.train(
        train=df_target_train_normalized,
        epochs=n_epochs,
        batch_size=n_batch_size,
        sample_interval=n_sample_interval,
        adding="paper_target",
    )

    df_syn_target = synthesize(Q_target_gen, gan_target, cond, SEED)

    df_syn_target.to_csv(data_path / f"exGAN_{SEED}/syn_target.csv", index=False)

    # For the Release-only Variant
    df_aux_train_syn = synthesize(df_aux_train, gan_target, cond, SEED)
    df_aux_train_syn.to_csv(data_path / f"exGAN_{SEED}/aux_train_syn.csv", index=False)
    Q_aux_gen_syn = synthesize(Q_aux_gen, gan_target, cond, SEED)
    Q_aux_gen_syn.to_csv(data_path / f"exGAN_{SEED}/Q_aux_gen_syn.csv", index=False)
    Q_aux_test_syn = synthesize(Q_aux_test, gan_target, cond, SEED)
    Q_aux_test_syn.to_csv(data_path / f"exGAN_{SEED}/Q_aux_test_syn.csv", index=False)

    lat_centroid_aux_syn = df_aux_train_syn["lat"].sum() / len(df_aux_train_syn)
    lon_centroid_aux_syn = df_aux_train_syn["lon"].sum() / len(df_aux_train_syn)

    scale_factor_aux_syn = max(
        max(
            abs(df_aux_train_syn["lat"].max() - lat_centroid_aux_syn),
            abs(df_aux_train_syn["lat"].min() - lat_centroid_aux_syn),
        ),
        max(
            abs(df_aux_train_syn["lon"].max() - lon_centroid_aux_syn),
            abs(df_aux_train_syn["lon"].min() - lon_centroid_aux_syn),
        ),
    )

    gan_aux_syn = LSTM_Traj_exGAN(
        latent_dim,
        keys,
        vocab_size,
        max_length,
        lat_centroid_aux_syn,
        lon_centroid_aux_syn,
        scale_factor_aux_syn,
        SEED,
        all_params_path=GAN_PATH,
    )
    df_aux_train_syn_normalized = df_aux_train_syn.copy()
    df_aux_train_syn_normalized["lat"] = df_aux_train_syn_normalized["lat"].apply(
        lambda x: x - lat_centroid_aux_syn
    )
    df_aux_train_syn_normalized["lon"] = df_aux_train_syn_normalized["lon"].apply(
        lambda x: x - lon_centroid_aux_syn
    )
    gan_aux_syn.train(
        train=df_aux_train_syn_normalized,
        epochs=n_epochs,
        batch_size=n_batch_size,
        sample_interval=n_sample_interval,
        adding="paper_auxiliary_synthetic_only",
    )
    df_syn_aux_synthetic_only = synthesize(Q_aux_gen_syn, gan_aux_syn, cond, SEED)
    df_syn_aux_synthetic_only.to_csv(
        data_path / f"exGAN_{SEED}/syn_aux_synthetic_only.csv", index=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", default="daily_geolife", type=str
    )  #  weekly_FS-NYC daily_geolife
    parser.add_argument(
        "--dataset_path", default=r"../../data/daily_geolife", type=str
    )  #  weekly_FS-NYC daily_geolife
    parser.add_argument("--seed", type=int, default=2023)
    args = parser.parse_args()
    train_split(args)
