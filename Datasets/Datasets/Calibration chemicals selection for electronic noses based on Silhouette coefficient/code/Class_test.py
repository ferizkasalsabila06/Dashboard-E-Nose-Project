# coding=utf-8
import random

import pandas as pd
import numpy as np
import os  #文件与路径
# import xlrd  #读取excel文件
import matplotlib.pyplot as plt   #Tip:模块导入部分存在问题，目前解决办法：用matlab画图
from sklearn.decomposition import PCA  #加载PCA算法包
from sklearn import preprocessing  #数据标准化会用到
from sklearn import metrics     #计算误差会用到
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler
from mpl_toolkits.mplot3d import Axes3D
from sklearn import decomposition
import random
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis # 用于LDA 线性判别分析
from sklearn.model_selection import train_test_split # 数据集的分割函数
from sklearn.metrics import classification_report # 混淆矩阵
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples, silhouette_score
import matplotlib.cm as cm
from sklearn.datasets import make_blobs
import math
import csv
import operator
import random
# 导入KNN 分类器
from sklearn.neighbors import KNeighborsClassifier
# 导入数据集拆分工具
from sklearn.model_selection import train_test_split
import xlrd
import csv


# In[]
# 数据的读取与划分

# 批量读取路径下所有文件（未漂移数据）
def eachFile(path):
    '''
    文件路径读取
    :param path:数据文件夹路径
    :return: 数据路径，数据文件夹名字
    '''
    file_list = []
    item = []
    pathdir = os.listdir(path)   #列出目录下所有目录和文件
    for allDir in pathdir:
        data_withoutdrift = os.path.join('%s%s'%(path, allDir))
        item.append(data_withoutdrift)
    for item_str in item:  #file_list中batch1和文件名没有间隔
        item_str = list(item_str)   #str---list
        item_str.insert(53,'/')
        item_str = ''.join(item_str)    #list---str
        file_list.append(item_str)
    return file_list, pathdir

# 获取文件对应的标签
def getLabel(pathdir):
    '''
    获得标签(浓度)
    :param pathdir: 获取数据文件名
    :return: 标签
    '''
    label_list = []
    # for itme in pathdir:
    label = pathdir.split('-')[1]  # 分割,split只能处理字符串，无法处理list表格，so 需要循环
    # if label == "015":
    #     return 1
    # if label == "034":
    #     return 2
    # if label == "036":
    #     return 3
    # if label == "106":
    #     return 4
    # if label == "274":
    #     return 5
    if label == "bingtong":
        return 1
    if label == "jiaben":
        return 2
    if label == "jiaquan":
        return 3
    if label == "yisuanyizhi":
        return 4
    # if label == "zhengbingcun":
    #     return 5
    # if label == "yibingcun":
    #     return 6
    if label == "yisuan":
        return 5
    if label == "yichun":
        return 6
    if label == "anqi":
        return 7
    if label == "zhengjiwan":
        return 8
    if label == "yiquan":
        return 9
    if label == "zhengdingan":
        return 10
    if label == "silvyixi":
        return 11
    if label == "siqingfunan":
        return 12
    if label == "ben":
        return 13
    if label == "yibingcun":
        return 14

# 滤波处理
def filter(file_list):
#df = pd.read_csv(filepath, header=None, encoding="gbk", names=["A","B","C","D","E"],
# skiprows=1, skipfooter=1, usecols=["A","B","C"], index_col=0, engine="python"
#     for data_path in file_list: #遍历文件夹里面的文件,list
    df = pd.read_csv(file_list, header=None, sep=" ")  # 读取文件, DataFrame
    # 遍历数据，从原始数据中提取传感器数据/修改数据
    sensor_data = df.iloc[:,5:51]  #需要切片，读取传感器数据
    sensor_data1 = np.array(sensor_data)
    sensor_data2 = sensor_data1.copy()
    #中值滤波
    t = 5  #滤波器的窗口
    m = len(sensor_data1)
    for j in range(t-1, m):
        for k in range(31):   #传感器个数，31个，取值范围0~30
            sum = np.sum(sensor_data1[j - t + 1:j + 1, k])   #求和
            min = np.amin(sensor_data1[j - t + 1:j + 1, k])  #求最小值
            max = np.amax(sensor_data1[j - t + 1:j + 1, k])  #求最大值
            sensor_data2[j, k] = (sum - max - min) / (t - 2)  #q求滤波后的值
    sensor_data2 = pd.DataFrame(sensor_data2)
    return sensor_data2

# # 特征提取(1个特征情况)
# def feature_extractor(file_list,pathdir):
#     '''特征提取'''
#     sensor_data = filter(file_list)  # 滤波操作，传感器数据（滤波之后）  #Tip: 传感器数据读入并非1440个数据，会多几个1449
#     sensor_data = sensor_data.values  # numpy.ndarray，1449*31
#     feature = []
#     label_list = getLabel(pathdir)  # 获取label，标签
#     # 传感器的数据分为三个阶段：基线、响应、清洗阶段,采样频率1Hz，采样点1440个
#     # e-nose分为浓缩模式和预浓缩模式；ptime=[2,1,6,0,15]*60
#     ptime = [2, 1, 6, 0, 15]
#     time_baseline0 = ptime[0] * 60  # 基线阶段，从120s开始
#     time_baseline1 = (ptime[0] + ptime[1]) * 60  # 基线阶段，从120s——180s
#     time_sample0 = time_baseline1 + 1  # 进样阶段
#     time_sample1 = time_sample0 + ptime[2] * 60  # 进样阶段，从181——541S
#     # for item in sensor_data:
#     for i in range(46):  # 传感器46个，范围0-45
#         baseline = np.mean(sensor_data[time_baseline0:time_baseline1, i])  # 基线阶段，采用基线阶段的均值
#         injection_sort = sensor_data[time_sample0:time_sample1, i]  # 进样阶段
#         steady = np.mean(injection_sort[-40:])  # 进样阶段的后40个数据点的均值作为稳态值
#         steady_value = steady - baseline  # 稳态值-基线
#         feature.extend([steady_value])
#         # data_baseline.extend([baseline])
#     feature.extend([label_list])
#     # data_baseline.extend([label_baseline])
#     return feature
# 特征提取(动态特征+静态特征)
def feature_extractor(file_list,pathdir):
    '''特征提取'''
    sensor_data = filter(file_list)  # 滤波操作，传感器数据（滤波之后）  #Tip: 传感器数据读入并非1440个数据，会多几个1449
    # 删除掉无响应的传感器，2和4
    sensor_data = sensor_data.drop(2, axis=1)  #该传感器只在预浓缩模式下才会工作
    sensor_data = sensor_data.drop(10, axis=1)  # 该传感器损坏
    sensor_data = sensor_data.drop(24, axis=1)  # 该传感器损坏
    # sensor_data = sensor_data.drop(4, axis=1)
    sensor_data = sensor_data.values  # numpy.ndarray，1449*31
    label_list = getLabel(pathdir)  # 获取label，标签
    # 特征提取，共8个特征
    feature = []  # 存放所有特征的矩阵
    feature1 = [] # 传感器响应值-基线稳定值 △R
    # feature2 = [] # feature1的归一化，max-min / min, 有可能造成数据出错，由于除法会出现一个0
    feature3 = [] # y[k]=(1-a)y[k-1]+a(r[k]-r[k-1]), 进样阶段上升的动态信息
    feature4 = []
    feature5 = []
    feature6 = []
    feature7 = []
    feature8 = []

    # 传感器的数据分为三个阶段：基线、响应、清洗阶段,采样频率1Hz，采样点1440个
    # e-nose分为浓缩模式和预浓缩模式；ptime=[2,1,6,0,15]*60
    ptime = [2, 1, 6, 0, 15]
    time_baseline0 = ptime[0] * 60  # 基线阶段，从120s开始
    time_baseline1 = (ptime[0] + ptime[1]) * 60  # 基线阶段，从120s——180s
    time_sample0 = time_baseline1 + 1  # 进样阶段
    time_sample1 = time_sample0 + ptime[2] * 60  # 进样阶段，从181——541S
    # for item in sensor_data:
    for i in range(sensor_data.shape[1]):  # 传感器46个，范围0-45
        baseline = np.mean(sensor_data[time_baseline0:time_baseline1, i])  # 基线阶段，采用基线阶段的均值
        injection_sort = sensor_data[time_sample0:time_sample1, i]  # 进样阶段
        steady = np.mean(injection_sort[-40:])  # 进样阶段的后40个数据点的均值作为稳态值
        steady_value = steady - baseline  # 稳态值-基线
        # steady_value_normalized = steady_value / (baseline + 1e-8) # （稳态值 - 基线）/ 基线
        feature1.extend([steady_value])  # 获取feature1的数据
        # feature2.extend([steady_value_normalized]) # 获取feature2的数据

        # 计算传感器动态特性ema， [1] 2012-Chemical gas sensor drift compensation using classifier ensembles
        moving_avg_transform1 = 0 # mea初始值为0
        moving_avg_transform2 = 0  # mea初始值为0
        moving_avg_transform3 = 0  # mea初始值为0
        moving_avg_transform4 = 0  # mea初始值为0
        a1 = 0.001
        a2 = 0.01
        a3 = 0.1
        a4 = 1
        ema1 = []
        ema2 = []
        ema3 = []
        ema4 = []
        for j in range(time_baseline1, time_sample1):
            moving_avg_transform1 = (1 - a1) * moving_avg_transform1 + a1 * (sensor_data[j, i] - sensor_data[j-1, i])
            ema1.extend([moving_avg_transform1])
            ema1_max = max(ema1)  # 寻找最大值, 数据类型为float64

            moving_avg_transform2 = (1 - a2) * moving_avg_transform2 + a2 * (sensor_data[j, i] - sensor_data[j - 1, i])
            ema2.extend([moving_avg_transform2])
            ema2_max = max(ema2)  # 寻找最大值, 数据类型为float64

            moving_avg_transform3 = (1 - a3) * moving_avg_transform3 + a3 * (sensor_data[j, i] - sensor_data[j - 1, i])
            ema3.extend([moving_avg_transform3])
            ema3_max = max(ema3)  # 寻找最大值, 数据类型为float64

            moving_avg_transform4 = (1 - a4) * moving_avg_transform4 + a4 * (sensor_data[j, i] - sensor_data[j - 1, i])
            ema4.extend([moving_avg_transform4])
            ema4_max = max(ema4)  # 寻找最大值, 数据类型为float64

        feature3.extend([ema1_max])
        feature4.extend([ema2_max])
        feature5.extend([ema3_max])
        feature6.extend([ema4_max])

        # data_baseline.extend([baseline]) # 返回基线数据

    feature = feature1 + feature3 + feature4 + feature5 + feature6
    feature.extend([label_list])
    # data_baseline.extend([label_baseline])
    return feature

# 基线数据获取
def baseline_extractor(file_list,pathdir):
    '''基线提取'''
    sensor_data = filter(file_list)  # 滤波操作，传感器数据（滤波之后）  #Tip: 传感器数据读入并非1440个数据，会多几个1449
    sensor_data = sensor_data.values  # numpy.ndarray，1449*31
    data_baseline = []
    label_baseline = 0  # 基线部分的label人为设置为0
    # 传感器的数据分为三个阶段：基线、响应、清洗阶段,采样频率1Hz，采样点1440个
    # e-nose分为浓缩模式和预浓缩模式；ptime=[2,1,6,0,15]*60
    ptime = [2, 1, 6, 0, 15]
    time_baseline0 = ptime[0] * 60  # 基线阶段，从120s开始
    time_baseline1 = (ptime[0] + ptime[1]) * 60  # 基线阶段，从120s——180s
    time_sample0 = time_baseline1 + 1  # 进样阶段
    time_sample1 = time_sample0 + ptime[2] * 60  # 进样阶段，从181——541S
    for i in range(46):  # 传感器46个，范围0-45
        baseline = np.mean(sensor_data[time_baseline0:time_baseline1, i])  # 基线阶段，采用基线阶段的均值
        data_baseline.extend([baseline])
    data_baseline.extend([label_baseline])
    return data_baseline

# 数据获取
def data_acquisition(file_list,pathdir):
    features = []
    # baselines = []
    for i in range(len(file_list)):
        feature = feature_extractor(file_list[i], pathdir[i])
        # data_baseline = baseline_extractor(file_list[i], pathdir[i])
        features.append(feature)
        # baselines.append(data_baseline)
    features = np.array(features)
    features = pd.DataFrame(features)
    # features.to_excel(r'feature_data.xlsx', index=False)
    # features.to_csv(r'feature_data.csv', index=False)
    # baselines = np.array(baselines)
    # baselines = pd.DataFrame(baselines)
    # baselines.to_excel(r'baseline_data.xlsx', index=False)
    # return features, baselines
    return features

# 数据标准化, nomalization_pattern= 0 ,1, 2  min-max, zscore, L2
def normalization(file_list, pathdir):
    # feature, baseline = data_acquisition(file_list, pathdir)  # 数据集引入基线数据，标签为0
    feature = data_acquisition(file_list, pathdir)
    features = feature
    # features = features.append(baseline, ignore_index=True)
    data = features.iloc[:, 0:features.shape[1] - 1]  # 导入数据，需要避开label的影响
    label = features.iloc[:, [features.shape[1] -1]]  # 获取标签信息
    # label = label_change(label)   #标签转换
    data = np.array(data)
    # label = np.array(label)
    # Z- Score标准化
    # 建立standardScaler对象
    zscore = preprocessing.StandardScaler()
    # 标准化处理
    data_zs = zscore.fit_transform(data)
    data_zs = pd.DataFrame(data_zs)
    data_zs.insert(data_zs.shape[1], '46', label)
    data_zs = data_zs.reset_index(drop=True)
    return data_zs

# code PCA降维-2D
def biplot(reduced_data, pc):
    """
       plot compositional biplot for two principle components
    :param reduced_data: data processed by PCA
    :param pc: all the principle components
    :return:
    """
    normalized_data = reduced_data
    n = pc
    y = normalized_data.iloc[:, 215]
    x = normalized_data.iloc[:, 0:215]
    # pca = PCA(n_components=n) # 普通PCA使用方法
    pca = decomposition.PCA(n_components=n) # PCA可以通过调用‘from sklearn import decomposition’简单实现
    reduced_x = pca.fit_transform(x)
    # # 计算主成分
    # pca.fit(x)
    # pca.explained_variance_  #贡献方差，即特征根
    # pca.explained_variance_ratio_ # 方差贡献度
    # pca.components_ # 成分矩阵
    # # K1_spss = pca.components_ / np.sqrt(pca.explained_variance_.reshape(-1,1)) # 成分得分系数矩阵
    # k1_spss = pca.components_.T
    #
    # # 确定权重
    # # 求指标在不同主成分线性组合中的系数
    # weight = (np.dot(k1_spss, pca.explained_variance_ratio_)) / np.sum(pca.explained_variance_ratio_)
    # print('weight', weight)
    #
    # weight_weight = weight/np.sum(weight)
    # print('weight_weight:', weight_weight)
    # j = 0
    # Weights = []
    # for j in range(len(K1_spss)):
    #     for i in range(len(pca.explained_variance_)):
    #         Weights_coefficient = np.sum(100 * (pca.explained_variance_ratio_[i])) * (K1_spss[i][j]) / np.sum(
    #             pca.explained_variance_ratio_)
    #     j = j + 1
    #     Weights.append(np.float(Weights_coefficient))
    # print('Weights', Weights)
    # # 对权重结果进行归一化
    # Weights = pd.DataFrame(Weights)
    # Weights1 = preprocessing.MinMaxScaler().fit(Weights)
    # Weights2 = Weights1.transform(Weights)
    # print('Weights2', Weights2)

    red_x, red_y = [], []
    blue_x, blue_y = [], []
    green_x, green_y = [], []
    gray_x, gray_y = [], []
    gold_x, gold_y = [], []
    black_x, black_y = [], []
    tomato_x, tomato_y = [], []
    pureple_x, pureple_y = [], []
    orange_x,  orange_y = [], []
    lime_x, lime_y = [], []
    dimgray_x,  dimgray_y = [], []
    yellow_x, yellow_y = [], []
    brown_x, brown_y = [], []
    pink_x,  pink_y = [], []

    for i in range(len(reduced_x)):
        if y[i] == 1:
            red_x.append(reduced_x[i][0])
            red_y.append(reduced_x[i][1])
        elif y[i] == 2:
            blue_x.append(reduced_x[i][0])
            blue_y.append(reduced_x[i][1])
        elif y[i] == 3:
            green_x.append(reduced_x[i][0])
            green_y.append(reduced_x[i][1])
        elif y[i] == 4:
            gray_x.append(reduced_x[i][0])
            gray_y.append(reduced_x[i][1])
        elif y[i] == 5:
            gold_x.append(reduced_x[i][0])
            gold_y.append(reduced_x[i][1])
        # elif y[i] == 5:
        #     gold_x.append(reduced_x[i][0])
        #     gold_y.append(reduced_x[i][1])
        elif y[i] == 6:
            black_x.append(reduced_x[i][0])
            black_y.append(reduced_x[i][1])
        # else:
        #     green_x.append(reduced_x[i][0])
        #     green_y.append(reduced_x[i][1])
        elif y[i] == 7:
            tomato_x.append(reduced_x[i][0])
            tomato_y.append(reduced_x[i][1])
        elif y[i] == 8:
            pureple_x.append(reduced_x[i][0])
            pureple_y.append(reduced_x[i][1])
        elif y[i] == 9:
            orange_x.append(reduced_x[i][0])
            orange_y.append(reduced_x[i][1])
        elif y[i] == 10:
            lime_x.append(reduced_x[i][0])
            lime_y.append(reduced_x[i][1])
        elif y[i] == 11:
            dimgray_x.append(reduced_x[i][0])
            dimgray_y.append(reduced_x[i][1])
        elif y[i] == 12:
            yellow_x.append(reduced_x[i][0])
            yellow_y.append(reduced_x[i][1])
        elif y[i] == 13:
            brown_x.append(reduced_x[i][0])
            brown_y.append(reduced_x[i][1])
        elif y[i] == 14:
            pink_x.append(reduced_x[i][0])
            pink_y.append(reduced_x[i][1])

    # 可视化
    plt.scatter(red_x, red_y, c='r', marker='o')
    plt.scatter(blue_x, blue_x, c='b', marker='o')
    plt.scatter(green_x, green_y, c='g', marker='o')
    plt.scatter(gray_x, gray_y, c='gray', marker='o')
    plt.scatter(gold_x, gold_y, c='gold', marker='o')
    plt.scatter(black_x, black_y, c='black', marker='o')
    plt.scatter(tomato_x, tomato_y, marker='o')
    plt.scatter(pureple_x, pureple_y, marker='o')  # 不知道C是什么，选择默认
    plt.scatter(orange_x, orange_y, c='orange', marker='o')
    plt.scatter(lime_x, lime_y, c='lime', marker='o')
    plt.scatter(dimgray_x, dimgray_y, marker='o')  # 不知道C是什么，选择默认
    plt.scatter(yellow_x, yellow_y, marker='o')
    plt.scatter(brown_x, brown_y, c='brown', marker='o')
    plt.scatter(pink_x, pink_y, marker='o')

    # 添加图例
    # plt.legend(fontsize = 'large') # 设置图例大小
    plt.legend(["Acetone", "Toluol", "Formaldehyde", "Ethyl acetate", "Acetic acid", "Ethanol", "Ammonia", "N-hexane",
                "Acetaldehyde","N-butylamine","Tetrachloroethene","Tetrahydrofuran","Benzene","2-Propanol"],fontsize = 'xx-large')
    # plt.legend(["bingtong", "jiaben", "jiaquan", "yisuanyizhi", "yisuan", "yichun", "anqi", "zhengjiwan",
    #             "yiquan", "zhengdingan", "silvyixi", "siqingfunan", "ben", "yibingcun"])
    # plt.legend(["jinyinhua","huangling","zhimu","aiye","guanghuoxiang"])
    plt.xlabel("PC1(34.55%)", fontsize=30)
    plt.ylabel("PC2(7.16%)", fontsize=30)
    plt.xticks(fontsize=25)
    plt.yticks(fontsize=25)
    # plt.title("Calibration experiment of general electronic nose")
    plt.show()
    # save_fig("Calibration experiment of general electronic nose")
    return x, y

# code PCA降维-3D
def plot_PCA_3D(reduced_data, pc):
    """
       draw a static componential plot in 3d for three principle components
    :param reduced_data: data processed by PCA
    :param pc: all the principle components
    :return:
    """
    normalized_data = reduced_data
    n = pc
    y = normalized_data.iloc[:, 215]
    x = normalized_data.iloc[:, 0:215]
    # pca = PCA(n_components=3)
    pca = decomposition.PCA(n_components=n)  # PCA可以通过调用‘from sklearn import decomposition’简单实现
    reduced_x = pca.fit_transform(x)

    red_x, red_y, red_z  = [], [], []
    blue_x, blue_y, blue_z = [], [],[]
    green_x, green_y, green_z = [], [], []
    gray_x, gray_y, gray_z = [], [], []
    gold_x, gold_y, gold_z = [], [], []
    black_x, black_y, black_z = [], [], []
    tomato_x, tomato_y, tomato_z = [], [], []
    pureple_x, pureple_y,pureple_z = [], [], []
    orange_x,  orange_y, orange_z = [], [], []
    lime_x, lime_y,lime_z = [], [], []
    dimgray_x,  dimgray_y,dimgray_z = [], [], []
    yellow_x, yellow_y,yellow_z = [], [], []
    brown_x, brown_y, brown_z = [], [], []
    pink_x,  pink_y, pink_z = [], [], []

    for i in range(len(reduced_x)):
        if y[i] == 1:
            red_x.append(reduced_x[i][0])
            red_y.append(reduced_x[i][1])
            red_z.append(reduced_x[i][2])
        elif y[i] == 2:
            blue_x.append(reduced_x[i][0])
            blue_y.append(reduced_x[i][1])
            blue_z.append(reduced_x[i][2])
        elif y[i] == 3:
            green_x.append(reduced_x[i][0])
            green_y.append(reduced_x[i][1])
            green_z.append(reduced_x[i][2])
        elif y[i] == 4:
            gray_x.append(reduced_x[i][0])
            gray_y.append(reduced_x[i][1])
            gray_z.append(reduced_x[i][2])
        elif y[i] == 5:
            gold_x.append(reduced_x[i][0])
            gold_y.append(reduced_x[i][1])
            gold_z.append(reduced_x[i][2])
        # elif y[i] == 5:
        #     gold_x.append(reduced_x[i][0])
        #     gold_y.append(reduced_x[i][1])
        elif y[i] == 6:
            black_x.append(reduced_x[i][0])
            black_y.append(reduced_x[i][1])
            black_z.append(reduced_x[i][2])
        # else:
        #     green_x.append(reduced_x[i][0])
        #     green_y.append(reduced_x[i][1])
        elif y[i] == 7:
            tomato_x.append(reduced_x[i][0])
            tomato_y.append(reduced_x[i][1])
            tomato_z.append(reduced_x[i][2])
        elif y[i] == 8:
            pureple_x.append(reduced_x[i][0])
            pureple_y.append(reduced_x[i][1])
            pureple_z.append(reduced_x[i][2])
        elif y[i] == 9:
            orange_x.append(reduced_x[i][0])
            orange_y.append(reduced_x[i][1])
            orange_z.append(reduced_x[i][2])
        elif y[i] == 10:
            lime_x.append(reduced_x[i][0])
            lime_y.append(reduced_x[i][1])
            lime_z.append(reduced_x[i][2])
        elif y[i] == 11:
            dimgray_x.append(reduced_x[i][0])
            dimgray_y.append(reduced_x[i][1])
            dimgray_z.append(reduced_x[i][2])
        elif y[i] == 12:
            yellow_x.append(reduced_x[i][0])
            yellow_y.append(reduced_x[i][1])
            yellow_z.append(reduced_x[i][2])
        elif y[i] == 13:
            brown_x.append(reduced_x[i][0])
            brown_y.append(reduced_x[i][1])
            brown_z.append(reduced_x[i][2])
        elif y[i] == 14:
            pink_x.append(reduced_x[i][0])
            pink_y.append(reduced_x[i][1])
            pink_z.append(reduced_x[i][2])

    # 可视化
    fig = plt.figure()
    ax = Axes3D(fig)

    ax.scatter(red_x, red_y, red_z, c='r', marker='o')
    ax.scatter(blue_x, blue_x, blue_z, c='b', marker='o')
    ax.scatter(green_x, green_y, green_z, c='g', marker='o')
    ax.scatter(gray_x, gray_y, gray_z, c='gray', marker='o')
    ax.scatter(gold_x, gold_y, gold_z, c='gold', marker='o')
    ax.scatter(black_x, black_y, black_z, c='black', marker='o')
    ax.scatter(tomato_x, tomato_y, tomato_z, marker='o')
    ax.scatter(pureple_x, pureple_y, pureple_z, marker='o')  # 不知道C是什么，选择默认
    ax.scatter(orange_x, orange_y, orange_z, c='orange', marker='o')
    ax.scatter(lime_x, lime_y, lime_z, c='lime', marker='o')
    ax.scatter(dimgray_x, dimgray_y, dimgray_z, marker='o')  # 不知道C是什么，选择默认
    ax.scatter(yellow_x, yellow_y, yellow_z, marker='o')
    ax.scatter(brown_x, brown_y, brown_z, c='brown', marker='o')
    ax.scatter(pink_x, pink_y, pink_z, marker='o')

    ax.set_xlabel('PC1(34.55%)', fontsize=25)
    ax.set_ylabel('PC2(7.16%)', fontsize=25)
    ax.set_zlabel('PC3(5.48%)', fontsize=25)
    plt.legend(["Acetone", "Toluol", "Formaldehyde", "Ethyl acetate", "Acetic acid", "Ethanol", "Ammonia", "n-hexane",
                "Acetaldehyde","n-butylamine","Tetrachloroethene","Tetrahydrofuran","benzene","2-Propanol"], fontsize = 'large'
               ,loc = 'right'
               )
    # plt.title("Calibration experiment of general electronic nose")
    plt.show()

# # 计算欧拉距离
# def distEclud(x, y):
#     return np.sqrt(np.sum((x-y)**2)) # 计算欧式距离
#
# # 为给定数据集构建一个包含k个随机质心的集合
# def randCent(dataSet, k):
#     m,n = dataSet.shape
#     centroids = np.zeros((k,n))
#     for i in range(k):
#         index = int(np.random.uniform(0, m))
#         # centroids[i,:] = dataSet[index,:]
#         centroids[i,:] = np.array((dataSet.iloc[index,:]))  # 多维数据
#     return centroids
#
# # 使用k-means分类
# def KMeans(dataSet, k):
#     m = np.shape(dataSet)[0] # 行的数目
#     # 第一列村样本属于哪一簇
#     # 第二列存样本的到簇中心点的误差
#     clusterAssment = np.mat(np.zeros((m,2)))
#     clusterChange = True
#
#     # 第一步 初始化centroids
#     centroids = randCent(dataSet, k)
#     while clusterChange:
#         clusterChange= False
#         # 遍历所有的样本（行数）
#         for i in range(m):
#             minDist = 100000.0
#             minIndex = -1
#
#             # 遍历所有的质心
#             # 第二步 找出最近的质心
#             for j in range(k):
#                 # 计算出该样本到质心得欧式距离
#                 distance = distEclud(centroids[j,:], dataSet.iloc[i,:])
#                 if distance < minDist:
#                     minDist = distance
#                     minIndex = j
#             # 第三步 更新每一行样本的所属簇
#             if clusterAssment[i,0] != minIndex:
#                 clusterChange = True
#                 clusterAssment[i,:] = minIndex,minDist**2
#         # 第4步 更新质心
#         for j in range(k):
#             # pointsInCluster = dataSet[np.nonzero(clusterAssment[:,0].A == j)[0]] # 获取簇类所有的点
#             pointsInCluster = dataSet.iloc[np.nonzero(clusterAssment[:,0].A == j)[0]] # 获取簇类所有的点 多维
#             centroids[j,:] = np.mean(pointsInCluster,axis=0) # 对矩阵的行求均值
#     print("congratulations, cluster complete!")
#     return centroids, clusterAssment
#
# def showCluster(dataSet, k, centroids, clusterAssment):
#     m, n = dataSet.shape
#     # if n != 2:
#     #     print("数据不是二维的")
#     #     return 1
#
#     mark = ['or', 'ob', 'og', 'ok', '^r', '+r', 'sr', 'dr', '<r', 'pr']
#     if k > len(mark):
#         print("k值太大啦")
#         return 1
#     # 绘制所有的样本
#     for i in range(m):
#         markIndex = int(clusterAssment[i,0])
#         plt.plot(dataSet.iloc[i,0], dataSet.iloc[i,1], mark[markIndex])
#
#     mark = ['Dr', 'Db', 'Dg', 'Dk', '^b', '+b', 'sb', 'db', '<b', 'pb']
#     # 绘制质心
#     for i in range(k):
#         plt.plot(centroids[i,0], centroids[i,1], mark[i])
#     plt.title("K-means  K=3")
#     plt.show()

# 使用LDA 线性判别方法
def LDA_Zhang(X, y):
    # # 与sklearn中的LDA函数对比 画图
    # Ida = LinearDiscriminantAnalysis(n_components=2)
    # Ida.fit(X, y)
    # X_new = Ida.transform(X)
    # # print(X_new)
    # plt.figure(1)
    # plt.scatter(X_new[:,0], X_new[:,1], marker='o', c=y) # marker选择画图的形状，c选择颜色
    # plt.show()

    # # 数据划分，用于预测
    # x_train, x_test, y_train, y_test = train_test_split(X, y.values, test_size=0.3, random_state=0)
    # y_predict = Ida.predict(x_test) # 预测值
    #
    # print('The Accruacy of LDA is', Ida.score(x_test,y_test))
    # print(classification_report(y_test,y_predict))
    # print(metrics.confusion_matrix(y_test,y_predict)) # 混淆矩阵
    # end = time.process_time()
    # print('Running time: %s Seconds'%(end-start))

    # 绘制代用标签的图
    LDA = LinearDiscriminantAnalysis()
    LDA.fit(X, y)
    reduced_x = LDA.transform(X)

    red_x, red_y = [], []
    blue_x, blue_y = [], []
    green_x, green_y = [], []
    gray_x, gray_y = [], []
    gold_x, gold_y = [], []
    black_x, black_y = [], []
    tomato_x, tomato_y = [], []
    pureple_x, pureple_y = [], []
    orange_x, orange_y = [], []
    lime_x, lime_y = [], []
    dimgray_x, dimgray_y = [], []
    yellow_x, yellow_y = [], []
    brown_x, brown_y = [], []
    pink_x, pink_y = [], []

    for i in range(len(reduced_x)):
        if y[i] == 1:
            red_x.append(reduced_x[i][0])
            red_y.append(reduced_x[i][1])
        elif y[i] == 2:
            blue_x.append(reduced_x[i][0])
            blue_y.append(reduced_x[i][1])
        elif y[i] == 3:
            green_x.append(reduced_x[i][0])
            green_y.append(reduced_x[i][1])
        elif y[i] == 4:
            gray_x.append(reduced_x[i][0])
            gray_y.append(reduced_x[i][1])
        elif y[i] == 5:
            gold_x.append(reduced_x[i][0])
            gold_y.append(reduced_x[i][1])
        # elif y[i] == 5:
        #     gold_x.append(reduced_x[i][0])
        #     gold_y.append(reduced_x[i][1])
        elif y[i] == 6:
            black_x.append(reduced_x[i][0])
            black_y.append(reduced_x[i][1])
        # else:
        #     green_x.append(reduced_x[i][0])
        #     green_y.append(reduced_x[i][1])
        elif y[i] == 7:
            tomato_x.append(reduced_x[i][0])
            tomato_y.append(reduced_x[i][1])
        elif y[i] == 8:
            pureple_x.append(reduced_x[i][0])
            pureple_y.append(reduced_x[i][1])
        elif y[i] == 9:
            orange_x.append(reduced_x[i][0])
            orange_y.append(reduced_x[i][1])
        elif y[i] == 10:
            lime_x.append(reduced_x[i][0])
            lime_y.append(reduced_x[i][1])
        elif y[i] == 11:
            dimgray_x.append(reduced_x[i][0])
            dimgray_y.append(reduced_x[i][1])
        elif y[i] == 12:
            yellow_x.append(reduced_x[i][0])
            yellow_y.append(reduced_x[i][1])
        elif y[i] == 13:
            brown_x.append(reduced_x[i][0])
            brown_y.append(reduced_x[i][1])
        elif y[i] == 14:
            pink_x.append(reduced_x[i][0])
            pink_y.append(reduced_x[i][1])

    # 可视化
    plt.scatter(red_x, red_y, c='r', marker='o')
    plt.scatter(blue_x, blue_x, c='b', marker='o')
    plt.scatter(green_x, green_y, c='g', marker='o')
    plt.scatter(gray_x, gray_y, c='gray', marker='o')
    plt.scatter(gold_x, gold_y, c='gold', marker='o')
    plt.scatter(black_x, black_y, c='black', marker='o')
    plt.scatter(tomato_x, tomato_y, marker='o')
    plt.scatter(pureple_x, pureple_y, marker='o')  # 不知道C是什么，选择默认
    plt.scatter(orange_x, orange_y, c='orange', marker='o')
    plt.scatter(lime_x, lime_y, c='lime', marker='o')
    plt.scatter(dimgray_x, dimgray_y, marker='o')  # 不知道C是什么，选择默认
    plt.scatter(yellow_x, yellow_y, marker='o')
    plt.scatter(brown_x, brown_y, c='brown', marker='o')
    plt.scatter(pink_x, pink_y, marker='o')

    # 添加图例
    plt.legend(["Acetone", "Toluol", "Formaldehyde", "Ethyl acetate", "Acetic acid", "Ethanol", "Ammonia", "N-hexane",
                "Acetaldehyde", "N-butylamine", "Tetrachloroethene", "Tetrahydrofuran", "Benzene", "2-Propanol"],fontsize = 'xx-large')
    plt.xlabel("LDA1", fontsize=30)
    plt.ylabel("LDA2", fontsize=30)
    plt.xticks(fontsize=25)
    plt.yticks(fontsize=25)
    # plt.legend(["Acetone", "Toluol", "Formaldehyde", "Ethyl acetate", "Acetic acid", "Ethanol",
    #             "Acetaldehyde", "n-butylamine", "Tetrachloroethene", "Tetrahydrofuran", "benzene", "2-Propanol"])
    # plt.legend(["anqi", "jiaben", "jiaquan", "silvyixi", "siqingfunan", "yichun", "yisuan", "zhengdingan", "zhengjiwan"])
    # plt.legend(["bingtong", "jiaben", "jiaquan", "yisuanyizhi", "yisuan", "yichun", "anqi", "zhengjiwan",
    #             "yiquan", "zhengdingan", "silvyixi", "siqingfunan", "ben", "yibingcun"])
    # plt.legend(["jinyinhua","huangling","zhimu","aiye","guanghuoxiang"])
    # plt.xlabel("PC1(38.91%)", fontsize=20)
    # plt.ylabel("PC2(9.63%)", fontsize=20)
    # plt.title("Calibration experiment of general electronic nose")
    plt.show()
    # save_fig("Calibration experiment of general electronic nose")
    # return x, y
    # save_fig("Calibration experiment of general electronic nose")

# KNN算法
# 生成样本数据集 samples(样本数量) features(特征向量的维度) centers(类别个数)

def createDataSet(samples=100, features=2, centers=2):
    return make_blobs(n_samples=samples, n_features=features, centers=centers, cluster_std=1.0, random_state=8)

# 加载鸢尾花卉数据集 filename(数据集文件存放路径)
def loadIrisDataset(filename):
    with open(filename, 'rt') as csvfile:
        lines = csv.reader(csvfile)
        dataset = list(lines)
        for x in range(len(dataset)):
            for y in range(4):
                dataset[x][y] = float(dataset[x][y])
        return dataset

# 拆分数据集 dataset(要拆分的数据集) split(训练集所占比例) trainingSet(训练集) testSet(测试集)
def splitDataSet(dataSet, split, trainingSet=[], testSet=[]):
    for x in range(len(dataSet)):
        if random.random() <= split:
            trainingSet.append(dataSet[x])
        else:
            testSet.append(dataSet[x])

# 计算欧氏距离
def euclideanDistance(instance1, instance2, length):
    distance = 0
    for x in range(length):
        distance += pow((instance1[x] - instance2[x]), 2)
    return math.sqrt(distance)

# 选取距离最近的K个实例
def getNeighbors(trainingSet, testInstance, k):
    distances = []
    length = len(testInstance) - 1
    for x in range(len(trainingSet)):
        dist = euclideanDistance(testInstance, trainingSet[x], length)
        distances.append((trainingSet[x], dist))
    distances.sort(key=operator.itemgetter(1))

    neighbors = []
    for x in range(k):
        neighbors.append(distances[x][0])
    return neighbors

#  获取距离最近的K个实例中占比例较大的分类
def getResponse(neighbors):
    classVotes = {}
    for x in range(len(neighbors)):
        response = neighbors[x][-1]
        if response in classVotes:
            classVotes[response] += 1
        else:
            classVotes[response] = 1
    sortedVotes = sorted(classVotes.items(), key=operator.itemgetter(1), reverse=True)
    return sortedVotes[0][0]

# 计算准确率
def getAccuracy(testSet, predictions):
    correct = 0
    for x in range(len(testSet)):
        if testSet[x][-1] == predictions[x]:
            correct += 1
    return (correct / float(len(testSet))) * 100.0



if __name__ == "__main__":
    # 数据的读入、预处理、标准化[data---in]
    # 对于老吴的数据集
    # normalized_data = pd.read_excel(r"C:/Users/37859/Desktop/Z.xlsx")   # 读取的sheet1
    # # normalized_data = pd.read_excel(r"D:/重庆大学/自我学习/file/博士研究阶段相关资料/通用电子鼻/UCL_database/板间校准/陈希提取/B5.xlsx")
    # normalized_data = normalized_data.reset_index(drop=True)


    file_list, pathdir = eachFile(
        r"D:/重庆大学/自我学习/file/博士研究阶段相关资料/通用电子鼻/软件及校准实验数据/jiaozhdf")  # file_list, pathdir, label-list全局变量
    # file_list_df, pathdir_df = eachFile(
    #     r"D:/重庆大学/自我学习/file/博士研究阶段相关资料/通用电子鼻/软件及校准实验数据/jiaozhdf")  # file_list, pathdir, label-list全局变量
    normalized_data = normalization(file_list, pathdir)  # 数据的标准化
    # normalized_data_df = normalization(file_list_df, pathdir_df)  # 数据的标准化

    # # # # PCA降维 2D 和 3D
    data, label = biplot(normalized_data, 2) # 绘制PCA-2D图
    # data, label = plot_PCA_3D(normalized_data, 3) # 绘制PCA-3D图

    # # 用k-means分类
    # dataSet = normalized_data.iloc[:, 0:46]
    # centroids, clusterAssment = KMeans(dataSet, 3) # 使用k-means分类
    # # print('质心为：%s' % centroids)
    # # print('集群为：%s' % cluster)
    # showCluster(dataSet, 3, centroids, clusterAssment)

    # # LDA 线性判别分析法
    # X = normalized_data.iloc[:, 0:215]
    # y = normalized_data.iloc[:, 215]
    # y = y - 1
    # # 计算LDA的识别率
    # x_train, x_test, y_train, y_test = train_test_split(X, y.values, test_size=0.25, random_state=0)
    # LDA = LinearDiscriminantAnalysis
    # classifier = LDA(n_components=2)  # 分类器
    # # classifier.fit(x_train, y_train)  # 用数据进行训练
    # classifier.fit_transform(x_train, y_train)  # 用数据进行训练
    # y_predict = classifier.predict(x_test)
    # print('The Accruacy of LDA is', classifier.score(x_test, y_test))
    #
    # LDA_Zhang(X, y) # sklearn中的LDA函数调用 绘制LDA图
    # # # X = data.iloc[:, 0:30]
    # # # y = data.iloc[:, 30]
    # # LDA_Zhang(X, y) # sklearn中的LDA函数调用 绘制LDA图
    #
    #
    #
    # 计算轮廓系数
    # 获取数据
    # X, y = normalized_data.iloc[:, 0:215], normalized_data.iloc[:, 215]
    # 单纯是为了结合LDA与轮廓系数
    # LDA = LinearDiscriminantAnalysis()
    # LDA.fit(X, y-1)
    # reduced_x = LDA.transform(X)
    # X = reduced_x
    # PCA
    # X, y = normalized_data.iloc[:, 0:215], normalized_data.iloc[:, 215]
    # pca = decomposition.PCA(n_components=2)  # pca降维
    # reduced_x = pca.fit_transform(X)
    # X = reduced_x

    # for n_clusters in [14]:
    #     # 先设定我们想要分成的簇数
    #     n_clusters = n_clusters
    #     # 创建一个画布，画布上共有一行两列两个图
    #     fig, (ax1, ax2) = plt.subplots(1,2)
    #     # 画布尺寸，两个子图宽度共18，高度7
    #     fig.set_size_inches(18,7)
    #     # 第一图是我们的轮廓系数图像，是由各个簇的轮廓系数组成的横向条形图
    #     # 横向条形图的横坐标是我们的轮廓系数取值，横坐标是我们的每个样本，因为轮廓系数是对每一个样本进行计算的
    #
    #     # 首先要设定横坐标
    #     # 轮廓系数的取值在[-1,1]， 但我们至少希望轮廓系数是大于0的
    #     # 太长的衡坐标不利于我们的可视化，所有只设定x的取值范围在[-0.1，1]之间
    #     ax1.set_xlim([-0.1, 1])
    #     ax1.set_ylim([0, X.shape[0] + (n_clusters + 1) *10])
    #
    #     # 开始建模， 调用聚类好的标签
    #     clusterer = KMeans(n_clusters=n_clusters, random_state=10).fit(X)
    #     cluster_labels = clusterer.labels_
    #
    #     # cluster_labels = y - 1 # 老师的idea，不需要通过聚类
    #     # 调用轮廓系数分数，silhouette_score生成的是所有样本点的轮廓系数的均值
    #     # 两个簇需要输入的参数是，特征矩阵X和聚类完毕后的标签
    #     silhouette_avg = silhouette_score(X, cluster_labels)
    #
    #     # 用print来报一下结果，现在的簇数量下，整体轮廓系数究竟多少
    #     print("For n_clusters =", n_clusters,
    #           "The average silhouette_score is:", silhouette_avg)
    #
    #     # 调用silhouette_samples, 返回每个样本下的轮廓系数，这就是我们的横坐标。
    #     sample_silhouette_values = silhouette_samples(X, cluster_labels)
    #     # 首先设定y轴上的初始值
    #     y_lower = 10
    #     # 接下来， 对每一个簇进行循环
    #     for i in range(n_clusters):
    #         # 从样本的轮廓系数结果中抽取第i个簇的轮廓系数，并对她进行排序
    #         ith_cluster_silhouette_values = sample_silhouette_values[cluster_labels == i]
    #         # .sort()这个命令会直接改掉原数据的顺序
    #         ith_cluster_silhouette_values.sort()
    #         # 查看一个簇中究竟有多少个样本
    #         size_cluster_i = ith_cluster_silhouette_values.shape[0]
    #         # 这一个簇在y轴上的取值，应该是由初始值（y_lower）开始，到初始值加上这个簇中的样本数量结束（y_upper）
    #         y_upper = y_lower + size_cluster_i
    #
    #         # colormap库中，使用小数来调用颜色的函数
    #         # 在nipy_spectral([输入任意小数代表一个颜色])
    #         # 在我们希望看到的每个簇的颜色是不同的，我们需要的颜色种类刚好是循环的个数的种类
    #         # 只要能够确保，每次循环生成的小数是不同的，可以使用任意方式来获取小数
    #         # 可以使用i的浮点数除以n_clusters, 在不同的i下，自然生成不同的小数
    #         # 以确保所有的簇会有不同的颜色
    #         color = cm.nipy_spectral(float(i)/n_clusters)
    #
    #         # 开始填充子图1中的内容
    #         # fill_between是让一个范围中的柱状图都统一颜色的函数
    #         # fill_betweenx的范围是在纵坐标下
    #         # fill_betweeny的围是在横坐标下
    #         # fill_betweenx的参数应该输入（纵坐标下限，纵坐标上限， X轴上的取值，柱状图的颜色）
    #         ax1.fill_betweenx(np.arange(y_lower, y_upper)
    #                           ,ith_cluster_silhouette_values
    #                           ,facecolor = color
    #                           ,alpha=0.7)
    #         # 为每个簇的轮廓系数写上簇的编号，并且让簇的编号显示横坐标上每个条形图的中间位置
    #         # text的参数为（要显示编号的位置的横坐标， 要显示标号位置的纵坐标， 要显示的标号内容）
    #         ax1.text(-0.05
    #                  ,y_lower + 0.5 * size_cluster_i
    #                  ,str(i),fontsize=20)
    #         # 为下一个簇计算新的y轴上的初始值，是每一次迭代后，y的上限再加上10
    #         # 以此来保证，不同的簇的图像之间显示有空隙
    #         y_lower = y_upper + 10
    #     # 给图1加上标题，横坐标轴，纵坐标轴的标签
    #     ax1.set_title("The silhouette plot for the various clusters",fontsize=25)
    #     ax1.set_xlabel("The silhouette coefficient values", fontsize=25)
    #     ax1.set_ylabel("Cluster label", fontsize=25)
    #
    #     # 把整个数据集上的轮廓系数的均值以虚线的形式放到我们的图中
    #     ax1.axvline(x=silhouette_avg, color='red', linestyle="--")
    #
    #     # 让y轴上不显示任何刻度
    #     ax1.set_yticks([])
    #
    #     # 让x轴上的刻度显示为我们规定的刻度
    #     ax1.set_xticks=([-0.1, 0, 0.2, 0.4, 0.6, 0.8, 1])
    #
    #     # 开始对第二个图进行处理，首先先获取新颜色，由于这里没有循环，因此，我们需要一次性生成多个小数来获取多个颜色
    #     # cluster_labels.astype(float)是指将整数转为浮点数
    #     colors = cm.nipy_spectral(cluster_labels.astype(float) / n_clusters)
    #     ax2.scatter(X.iloc[:,0], X.iloc[:,1]
    #                 ,marker='o'
    #                 ,s=8
    #                 ,c=colors)
    #     # 把生成的质心放到图像中去
    #     # centers = clusterer.cluster_centers_
    #     # # Draw white circles at cluster centers
    #     # ax2.scatter(centers[:,0], centers[:,1], marker='x',c="red", alpha=1, s=200)
    #
    #     # 为图二设置标题，横坐标标题，纵坐标标题
    #     ax2.set_title("The visualization of the clustered data",fontsize=25)
    #     ax2.set_xlabel("Feature space for the 1st feature",fontsize=25)
    #     ax2.set_ylabel("Feature space for the 2st feature",fontsize=25)
    #
    #     #为整个图设置标题
    #     plt.suptitle(("Silhouette analysis for K-means clustering on sample data with n_clusters = %d" % n_clusters),
    #                  fontsize=30, fontweight='bold')
    #     # plt.suptitle(("Silhouette analysis for LDA on sample data with n_clusters = %d" % n_clusters),
    #     #              fontsize=30, fontweight='bold')
    #     # plt.suptitle(("Silhouette analysis for original data on sample data with n_clusters = %d" % n_clusters),
    #     #              fontsize=30, fontweight='bold')
    #     # plt.suptitle(("Silhouette analysis for PCA on sample data with n_clusters = %d" % n_clusters),
    #     #              fontsize=14, fontweight='bold')
    # # #
    #     plt.xticks(fontsize = 20)
    #     plt.yticks(fontsize = 23)
    #     plt.show()
