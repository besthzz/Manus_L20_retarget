#include "ManusDataPublisher.hpp"
#include "ManusSDKTypes.h"
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <thread>
#include "rclcpp/qos.hpp"
#include <chrono>

#include "ClientLogging.hpp"
#include <ament_index_cpp/get_package_share_directory.hpp>

using ManusSDK::ClientLog;
using namespace std::chrono_literals;

namespace
{
std::string SanitizeCalibrationStatusField(std::string p_Value)
{
    std::replace(p_Value.begin(), p_Value.end(), '\t', ' ');
    std::replace(p_Value.begin(), p_Value.end(), '\n', ' ');
    std::replace(p_Value.begin(), p_Value.end(), '\r', ' ');
    return p_Value;
}
}

ManusDataPublisher *ManusDataPublisher::s_Instance = nullptr;

ManusDataPublisher::ManusDataPublisher() : Node("manus_data_publisher")
{
    if (s_Instance != nullptr) {
        throw std::runtime_error("This can only be initialized once.");
    }
    s_Instance = this;

    // Initialize static variables
    m_LastLogTime = std::chrono::steady_clock::now();
    m_PublishCountMap.clear();

    m_LoadCalibration = declare_parameter<bool>("load_calibration", true);
    m_LeftCalibrationPath = declare_parameter<std::string>("left_calibration_path", "");
    m_RightCalibrationPath = declare_parameter<std::string>("right_calibration_path", "");
    m_CalibrationOutputDir = declare_parameter<std::string>(
        "calibration_output_dir",
        (std::filesystem::path(std::getenv("HOME") ? std::getenv("HOME") : ".") /
         ".config" / "manus" / "calibration").string());

    m_CalibrationStatusPublisher = create_publisher<std_msgs::msg::String>(
        "manus/calibration/status", rclcpp::QoS(20).reliable());
    m_CalibrationCommandSubscriber = create_subscription<std_msgs::msg::String>(
        "manus/calibration/command", 10,
        [this](const std_msgs::msg::String::SharedPtr msg) { OnCalibrationCommand(msg); });

    //Timer to publish the data
    m_PublishTimer = create_wall_timer(std::chrono::microseconds(8333), [this] { PublishCallback(); }); // 120Hz (matches Manus glove hardware refresh rate, 1000000/120≈8333μs)

    // initialize client
    ClientLog::print("Starting MANUS Data publisher!");

    auto t_Response = Initialize();
    if (t_Response != ClientReturnCode::ClientReturnCode_Success) {
        ClientLog::error("Failed to initialize the SDK. Are you sure the correct ManusSDKLibary is used?");
        throw std::runtime_error("Failed to initialize the SDK. Are you sure the correct ManusSDKLibary is used?");
    }
    ClientLog::print("MANUS Data publisher initialized.");

    // SDK is setup. so now go to main loop of the program.
    // first loop until we get a connection
    m_ConnectionType == ConnectionType::ConnectionType_Integrated
        ? ClientLog::print("MANUS data publisher is running in integrated mode.")
        : ClientLog::print("MANUS data publisher is connecting to MANUS Core.");

    while (Connect() != ClientReturnCode::ClientReturnCode_Success) {
        // not yet connected. wait
        ClientLog::print("MANUS data publisher could not connect, trying again in a second.");
        std::this_thread::sleep_for(std::chrono::milliseconds(1000));
    }

    //Handmotion is set to none by default having the raw skeleton data wrist rotation be static
    const SDKReturnCode t_HandMotionResult = CoreSdk_SetRawSkeletonHandMotion(m_HandMotion);
    if (t_HandMotionResult != SDKReturnCode::SDKReturnCode_Success) {
        ClientLog::error("Failed to set hand motion mode. The value returned was {}.", (int32_t) t_HandMotionResult);
    }
}

ManusDataPublisher::~ManusDataPublisher()
{
    // Stop all motors before the SDK is disconnected.  Use the publisher map
    // because it contains the real SDK glove IDs independently of topic order.
    const float t_ZeroVibration[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (const auto& t_Entry : m_GlovePublisher) {
        std::lock_guard<std::mutex> t_Lock(m_VibrationMutex);
        CoreSdk_VibrateFingersForGlove(t_Entry.first, t_ZeroVibration);
    }

    // loop is over. disconnect it all
    ClientLog::print("MANUS data publisher is done, shutting down.");
    ShutDown();

    s_Instance = nullptr;
}

/// @brief Initialize the sample console and the SDK.
/// This function attempts to resize the console window and then proceeds to initialize the SDK's interface.
ClientReturnCode ManusDataPublisher::Initialize()
{
    const ClientReturnCode t_IntializeResult = InitializeSDK();
    if (t_IntializeResult != ClientReturnCode::ClientReturnCode_Success) {
        return ClientReturnCode::ClientReturnCode_FailedToInitialize;
    }

    return ClientReturnCode::ClientReturnCode_Success;
}

/// @brief Initialize the sdk, register the callbacks and set the coordinate system.
/// This needs to be done before any of the other SDK functions can be used.
ClientReturnCode ManusDataPublisher::InitializeSDK()
{
    // Invalid connection type detected
    if (m_ConnectionType == ConnectionType::ConnectionType_Invalid ||
        m_ConnectionType == ConnectionType::ClientState_MAX_CLIENT_STATE_SIZE)
        return ClientReturnCode::ClientReturnCode_FailedToInitialize;

    SDKReturnCode t_InitializeResult = SDKReturnCode_Error;
    bool t_Remote = m_ConnectionType != ConnectionType::ConnectionType_Integrated;

    if(m_ConnectionType == ConnectionType::ConnectionType_Integrated){
        t_InitializeResult = CoreSdk_InitializeIntegrated();
    }
    else{
        t_InitializeResult = CoreSdk_InitializeCore();
    }

    if (t_InitializeResult != SDKReturnCode::SDKReturnCode_Success) {
        return ClientReturnCode::ClientReturnCode_FailedToInitialize;
    }

    const ClientReturnCode t_CallBackResults = RegisterAllCallbacks();
    if (t_CallBackResults != ::ClientReturnCode::ClientReturnCode_Success) {
        return t_CallBackResults;
    }

    CoordinateSystemVUH_Init(&m_CoordinateSystem);
    const SDKReturnCode t_CoordinateResult = CoreSdk_InitializeCoordinateSystemWithVUH(m_CoordinateSystem, m_WorldSpace);
    if (t_CoordinateResult != SDKReturnCode::SDKReturnCode_Success) {
        return ClientReturnCode::ClientReturnCode_FailedToInitialize;
    }

    return ClientReturnCode::ClientReturnCode_Success;
}

/// @brief When shutting down the application, it's important to clean up after the SDK and call it's shutdown function.
/// this will close all connections to the host, close any threads.
/// after this is called it is expected to exit the client program. If not you would need to reinitalize the SDK.
ClientReturnCode ManusDataPublisher::ShutDown()
{
    const SDKReturnCode t_Result = CoreSdk_ShutDown();
    if (t_Result != SDKReturnCode::SDKReturnCode_Success) {
        return ClientReturnCode::ClientReturnCode_FailedToShutDownSDK;
    }

    if (!PlatformSpecificShutdown()) {
        return ClientReturnCode::ClientReturnCode_FailedPlatformSpecificShutdown;
    }

    return ClientReturnCode::ClientReturnCode_Success;
}

/// @brief Used to register all the stream callbacks.
/// Callbacks that are registered functions that get called when a certain 'event' happens, such as data coming in.
/// All of these are optional, but depending on what data you require you may or may not need all of them. For this example we only implement the raw skeleton data.
ClientReturnCode ManusDataPublisher::RegisterAllCallbacks()
{
    const SDKReturnCode t_RegisterRawSkeletonCallbackResult = CoreSdk_RegisterCallbackForRawSkeletonStream(
        *OnRawSkeletonStreamCallback);
    if (t_RegisterRawSkeletonCallbackResult != SDKReturnCode::SDKReturnCode_Success) {
        ClientLog::error(
            "Failed to register callback function for processing raw skeletal data from Manus Core. The value returned was {}.",
            (int32_t) t_RegisterRawSkeletonCallbackResult);
        return ClientReturnCode::ClientReturnCode_FailedToInitialize;
    }

    const SDKReturnCode t_RegisterRawDeviceDataStreamCallbackResult = CoreSdk_RegisterCallbackForRawDeviceDataStream(
        *OnRawDeviceDataStreamCallback);
    if (t_RegisterRawDeviceDataStreamCallbackResult != SDKReturnCode::SDKReturnCode_Success) {
        ClientLog::error(
            "Failed to register callback function for processing raw device data from Manus Core. The value returned was {}.",
            (int32_t) t_RegisterRawDeviceDataStreamCallbackResult);
        return ClientReturnCode::ClientReturnCode_FailedToInitialize;
    }

    const SDKReturnCode t_RegisterLandscapeCallbackResult = CoreSdk_RegisterCallbackForLandscapeStream(
        *OnLandscapeCallback);
    if (t_RegisterLandscapeCallbackResult != SDKReturnCode::SDKReturnCode_Success) {
        ClientLog::error(
            "Failed to register callback function for processing landscape data from Manus Core. The value returned was {}.",
            (int32_t) t_RegisterLandscapeCallbackResult);
        return ClientReturnCode::ClientReturnCode_FailedToInitialize;
    }

    return ClientReturnCode::ClientReturnCode_Success;
}

/// Read latest data from the gloves and publish them as ros2 messages.
void ManusDataPublisher::PublishCallback()
{
    //Copy data
    m_RawSkeletonMutex.lock();
    std::map <uint32_t, ClientRawSkeleton> t_GloveDataMap = m_GloveDataMap;
    const uint32_t t_RawSkeletonStreamCount = m_LastRawSkeletonStreamCount;
    m_RawSkeletonMutex.unlock();

    m_RawSensorDataMutex.lock();
    std::map <uint32_t, RawDeviceData> t_RawSensorDataMap = m_RawSensorDataMap;
    m_RawSensorDataMutex.unlock();

    //Retrieve raw skeleton node info, should be identical for all gloves and is consistant for the used Core version
    if(m_NodeInfo == nullptr && !t_GloveDataMap.empty()){

        auto t_GloveData = t_GloveDataMap.begin();

        m_NodeInfo = new NodeInfo[t_GloveData->second.info.nodesCount];
        const SDKReturnCode t_Result = CoreSdk_GetRawSkeletonNodeInfoArray(t_GloveData->first, m_NodeInfo, t_GloveData->second.info.nodesCount);

        if (t_Result != SDKReturnCode::SDKReturnCode_Success)
        {
            ClientLog::error("Failed to get Raw Skeleton Hierarchy. The error given was {}.", (int32_t)t_Result);
            return;
        }
    }

    //Fetch latest landscape
    m_LandscapeMutex.lock();
    if(m_NewLandscape != nullptr){
        delete m_Landscape;
        m_Landscape = m_NewLandscape;
        m_NewLandscape = nullptr;
    }
    m_LandscapeMutex.unlock();

    //Construct message for each glove
    if (m_Landscape == nullptr) {
        ClientLog::error("Landscape is not initialized.");
        return;
    }

    static bool s_LicenseErrorShown = false;

    if (!s_LicenseErrorShown) {
        if (m_ConnectionType != ConnectionType::ConnectionType_Integrated) {
            if (!m_Landscape->settings.license.sdk) {
                ClientLog::error("It looks like you don't have a valid SDK license. Please connect a valid license key.");
                s_LicenseErrorShown = true;
                return;
            }
        } else {
            if (!m_Landscape->settings.license.integrated) {
                ClientLog::error("It looks like you don't have a valid SDK Integrated license. Please connect a valid license key.");
                s_LicenseErrorShown = true;
                return;
            }
        }
    }

    for (size_t i = 0; i < m_Landscape->gloveDevices.gloveCount; i++)
    {
        // Auto-load calibration file (once per hand)
        uint32_t t_GloveId = m_Landscape->gloveDevices.gloves[i].id;
        Side t_Side = m_Landscape->gloveDevices.gloves[i].side;

        if (t_Side == Side_Left && !m_LeftCalibrationLoaded) {
            if (LoadCalibrationFile(t_GloveId, t_Side)) {
                m_LeftCalibrationLoaded = true;
            }
        } else if (t_Side == Side_Right && !m_RightCalibrationLoaded) {
            if (LoadCalibrationFile(t_GloveId, t_Side)) {
                m_RightCalibrationLoaded = true;
            }
        }

        manus_ros2_msgs::msg::ManusGlove t_Msg;
        t_Msg.glove_id = t_GloveId;
        t_Msg.side = SideToString(m_Landscape->gloveDevices.gloves[i].side);

        const auto t_RawSkelIt = t_GloveDataMap.find(t_GloveId);
        if (t_RawSkelIt == t_GloveDataMap.end()) {
            const auto t_Now = std::chrono::steady_clock::now();
            const auto t_LastLogIt = m_LastMissingSkeletonLog.find(t_GloveId);
            if (t_LastLogIt == m_LastMissingSkeletonLog.end() ||
                t_Now - t_LastLogIt->second >= std::chrono::seconds(2)) {
                std::ostringstream t_AvailableIds;
                bool t_FirstId = true;
                for (const auto& t_Entry : t_GloveDataMap) {
                    if (!t_FirstId) {
                        t_AvailableIds << ", ";
                    }
                    t_AvailableIds << t_Entry.first;
                    t_FirstId = false;
                }
                ClientLog::error(
                    "Raw skeleton data not available for {} glove_id: {} "
                    "(stream_count={}, cached_ids=[{}])",
                    t_Side == Side_Right ? "right" : "left",
                    t_GloveId,
                    t_RawSkeletonStreamCount,
                    t_AvailableIds.str());
                m_LastMissingSkeletonLog[t_GloveId] = t_Now;
            }
            continue;
        }

        const ClientRawSkeleton& t_RawSkel = t_RawSkelIt->second;
        if(t_RawSkel.info.nodesCount == 0) continue;

        t_Msg.raw_node_count = t_RawSkel.info.nodesCount;

        for (const auto &node: t_RawSkel.nodes) {
            manus_ros2_msgs::msg::ManusRawNode t_Node;
            t_Node.node_id = node.id;
            t_Node.parent_node_id = m_NodeInfo[node.id].parentId;
            t_Node.joint_type = JointTypeToString(m_NodeInfo[node.id].fingerJointType);
            t_Node.chain_type = ChainTypeToString(m_NodeInfo[node.id].chainType);

            ManusVec3 t_Pos = node.transform.position;
            ManusQuaternion t_Rot = node.transform.rotation;

            geometry_msgs::msg::Pose t_Pose;
            t_Pose.position.x = t_Pos.x;
            t_Pose.position.y = t_Pos.y;
            t_Pose.position.z = t_Pos.z;
            t_Pose.orientation.x = t_Rot.x;
            t_Pose.orientation.y = t_Rot.y;
            t_Pose.orientation.z = t_Rot.z;
            t_Pose.orientation.w = t_Rot.w;

            t_Node.pose = t_Pose;

            t_Msg.raw_nodes.push_back(t_Node);
        }

        //Raw sensor data
        if (t_RawSensorDataMap.find(t_Msg.glove_id) != t_RawSensorDataMap.end()) {
            RawDeviceData t_RawSensorData = t_RawSensorDataMap[t_Msg.glove_id];

            if(t_RawSensorData.sensorCount > 0)
            {
                t_Msg.raw_sensor_count = t_RawSensorData.sensorCount;
                t_Msg.raw_sensor.resize(t_RawSensorData.sensorCount);

                geometry_msgs::msg::Quaternion t_Rot;

                t_Rot.x = t_RawSensorData.rotation.x;
                t_Rot.y = t_RawSensorData.rotation.y;
                t_Rot.z = t_RawSensorData.rotation.z;
                t_Rot.w = t_RawSensorData.rotation.w;
                t_Msg.raw_sensor_orientation = t_Rot;

                for (size_t i = 0; i < t_RawSensorData.sensorCount; i++)
                {
                    geometry_msgs::msg::Pose t_Pose;

                    t_Pose.position.x = t_RawSensorData.sensorData[i].position.x;
                    t_Pose.position.y = t_RawSensorData.sensorData[i].position.y;
                    t_Pose.position.z = t_RawSensorData.sensorData[i].position.z;
                    t_Pose.orientation.x = t_RawSensorData.sensorData[i].rotation.x;
                    t_Pose.orientation.y = t_RawSensorData.sensorData[i].rotation.y;
                    t_Pose.orientation.z = t_RawSensorData.sensorData[i].rotation.z;
                    t_Pose.orientation.w = t_RawSensorData.sensorData[i].rotation.w;
                    t_Msg.raw_sensor[i] = t_Pose;
                }
            }
        }

        //Find a publisher for the glove, if not present create one
        auto t_Publisher = m_GlovePublisher.find(t_Msg.glove_id);
        if(t_Publisher == m_GlovePublisher.end()){
            // Keep the public topic contract independent of connection order:
            // right hand is glove_0 and left hand is glove_1.
            const size_t t_TopicIndex =
                t_Side == Side_Left ? 1 : t_Side == Side_Right ? 0 : m_GlovePublisher.size();
            const std::string t_TopicName =
                "manus_glove_" + std::to_string(t_TopicIndex);
            auto t_NewPublisher = this->create_publisher<manus_ros2_msgs::msg::ManusGlove>(
                t_TopicName,
                rclcpp::SensorDataQoS());
            t_Publisher = m_GlovePublisher.emplace(t_Msg.glove_id, t_NewPublisher).first;

            const std::string t_VibrationTopic = t_TopicName + "/vibration_cmd";
            auto t_VibrationSubscriber = this->create_subscription<manus_ros2_msgs::msg::ManusVibrationCommand>(
                t_VibrationTopic,
                rclcpp::QoS(10).reliable(),
                [this, t_GloveId = t_Msg.glove_id](
                    const manus_ros2_msgs::msg::ManusVibrationCommand::SharedPtr p_Msg) {
                    if (!p_Msg || p_Msg->intensities.size() != 5) {
                        ClientLog::error(
                            "Ignoring vibration command for glove {}: expected 5 intensities.",
                            t_GloveId);
                        return;
                    }

                    float t_Intensities[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    for (size_t t_Index = 0; t_Index < 5; ++t_Index) {
                        t_Intensities[t_Index] = std::clamp(
                            p_Msg->intensities[t_Index], 0.0f, 1.0f);
                    }

                    std::lock_guard<std::mutex> t_Lock(m_VibrationMutex);
                    const SDKReturnCode t_Result = CoreSdk_VibrateFingersForGlove(
                        t_GloveId, t_Intensities);
                    if (t_Result != SDKReturnCode::SDKReturnCode_Success) {
                        ClientLog::error(
                            "Failed to vibrate MANUS glove {}: SDK error {}",
                            t_GloveId,
                            static_cast<int>(t_Result));
                    }
                });
            m_VibrationSubscribers.emplace(t_Msg.glove_id, t_VibrationSubscriber);
            ClientLog::print(
                "Subscribed to MANUS vibration topic {} for glove ID {}",
                t_VibrationTopic,
                t_Msg.glove_id);
        }


        if (t_Publisher->second) {
            t_Publisher->second->publish(t_Msg);
        }

        m_PublishCountMap[t_Msg.glove_id]++;

        auto t_Now = std::chrono::steady_clock::now();
        if (t_Now - m_LastLogTime >= std::chrono::seconds(10)) {
            std::ostringstream t_Oss;
            for (const auto& t_Entry : m_PublishCountMap) {
                t_Oss << "Glove ID: " << t_Entry.first << ", publishes in the last 10 seconds: " << t_Entry.second << "\n";
            }

            ClientLog::print(t_Oss.str().c_str());
            m_PublishCountMap.clear();
            m_LastLogTime = t_Now;
        }
    }
}

/// @brief the client will now try to connect to MANUS Core via the SDK when the ConnectionType is not integrated. These steps still need to be followed when using the integrated ConnectionType.
ClientReturnCode ManusDataPublisher::Connect()
{
    SDKReturnCode t_StartResult = CoreSdk_LookForHosts(5, false);
    if (t_StartResult != SDKReturnCode::SDKReturnCode_Success) {
        return ClientReturnCode::ClientReturnCode_FailedToFindHosts;
    }

    uint32_t t_NumberOfHostsFound = 0;
    SDKReturnCode t_NumberResult = CoreSdk_GetNumberOfAvailableHostsFound(&t_NumberOfHostsFound);
    if (t_NumberResult != SDKReturnCode::SDKReturnCode_Success) {
        return ClientReturnCode::ClientReturnCode_FailedToFindHosts;
    }

    if (t_NumberOfHostsFound == 0) {
        return ClientReturnCode::ClientReturnCode_FailedToFindHosts;
    }

    std::unique_ptr<ManusHost[]> t_AvailableHosts;
    t_AvailableHosts.reset(new ManusHost[t_NumberOfHostsFound]);

    SDKReturnCode t_HostsResult = CoreSdk_GetAvailableHostsFound(t_AvailableHosts.get(), t_NumberOfHostsFound);
    if (t_HostsResult != SDKReturnCode::SDKReturnCode_Success) {
        return ClientReturnCode::ClientReturnCode_FailedToFindHosts;
    }

    bool t_Autoconnect = m_Ip.empty();

    uint32_t t_HostSelection = 0;
    if(t_Autoconnect && t_NumberOfHostsFound != 0){
        ClientLog::print("Autoconnecting to the first host found.");
    }
    else{
        ClientLog::print("Looking for host with IP address: {}", m_Ip);
        for (size_t i = 0; i < t_NumberOfHostsFound; i++) {
            auto t_HostInfo = t_AvailableHosts[i];
            std::string t_HostAddr = t_HostInfo.ipAddress;
            std::string hostIp = t_HostAddr.substr(0, t_HostAddr.find(':'));
            if(hostIp == m_Ip){
                t_HostSelection = i;
                break;
            }
        }
    }

    SDKReturnCode t_ConnectResult = CoreSdk_ConnectToHost(t_AvailableHosts[t_HostSelection]);

    if (t_ConnectResult == SDKReturnCode::SDKReturnCode_NotConnected) {
        return ClientReturnCode::ClientReturnCode_FailedToConnect;
    }

    ClientLog::print("Manus Core connected.");
    return ClientReturnCode::ClientReturnCode_Success;
}

/// @brief This gets called when the client is connected and there is glove data available.
/// @param p_RawSkeletonStreamInfo contains the meta data on what data is available and needs to be retrieved from the SDK.
/// The data is not directly passed to the callback, but needs to be retrieved from the SDK for it to be used. This is demonstrated in the function below.
void ManusDataPublisher::OnRawSkeletonStreamCallback(const SkeletonStreamInfo *const p_RawSkeletonStreamInfo)
{
    if (s_Instance == nullptr || p_RawSkeletonStreamInfo == nullptr) {
        return;
    }

    std::lock_guard<std::mutex> t_Lock(s_Instance->m_RawSkeletonMutex);
    s_Instance->m_LastRawSkeletonStreamCount = p_RawSkeletonStreamInfo->skeletonsCount;

    for (uint32_t i = 0; i < p_RawSkeletonStreamInfo->skeletonsCount; i++) {
        ClientRawSkeleton t_NxtClientRawSkeleton;
        t_NxtClientRawSkeleton.info = {};

        const SDKReturnCode t_InfoResult = CoreSdk_GetRawSkeletonInfo(
            i, &t_NxtClientRawSkeleton.info);
        if (t_InfoResult != SDKReturnCode::SDKReturnCode_Success) {
            ClientLog::error(
                "Failed to get raw skeleton info at index {} (stream_count={}, error={}).",
                i,
                p_RawSkeletonStreamInfo->skeletonsCount,
                static_cast<int32_t>(t_InfoResult));
            continue;
        }

        // Retrieves info on the skeletonData, like deviceID and the amount of nodes.
        t_NxtClientRawSkeleton.nodes.resize(t_NxtClientRawSkeleton.info.nodesCount);
        t_NxtClientRawSkeleton.info.publishTime = p_RawSkeletonStreamInfo->publishTime;

        // Retrieves the skeletonData, which contains the node data.
        const SDKReturnCode t_DataResult = CoreSdk_GetRawSkeletonData(
            i,
            t_NxtClientRawSkeleton.nodes.data(),
            t_NxtClientRawSkeleton.info.nodesCount);
        if (t_DataResult != SDKReturnCode::SDKReturnCode_Success) {
            ClientLog::error(
                "Failed to get raw skeleton data at index {} for glove_id {} "
                "(nodes={}, error={}).",
                i,
                t_NxtClientRawSkeleton.info.gloveId,
                t_NxtClientRawSkeleton.info.nodesCount,
                static_cast<int32_t>(t_DataResult));
            continue;
        }

        s_Instance->m_GloveDataMap.insert_or_assign(
            t_NxtClientRawSkeleton.info.gloveId,
            std::move(t_NxtClientRawSkeleton));
    }
}

void ManusDataPublisher::OnRawDeviceDataStreamCallback(const RawDeviceDataInfo *const p_RawDeviceDataInfo)
{
    if (s_Instance)
    {
        std::vector<RawDeviceData> t_NewData;
        t_NewData.resize(p_RawDeviceDataInfo->rawDeviceDataCount);

        s_Instance->m_RawSensorDataMutex.lock();

        for (uint32_t i = 0; i < p_RawDeviceDataInfo->rawDeviceDataCount; i++)
        {
            CoreSdk_GetRawDeviceData(i, &t_NewData[i]);
            s_Instance->m_RawSensorDataMap.insert_or_assign(t_NewData[i].id, t_NewData[i]);
        }

        s_Instance->m_RawSensorDataMutex.unlock();
    }

}

void ManusDataPublisher::OnLandscapeCallback(const Landscape* const p_Landscape)
{
	if (s_Instance == nullptr)return;

	Landscape* t_Landscape = new Landscape(*p_Landscape);
	static std::map<uint32_t, std::string> s_LastLandscapeState;
	for (size_t i = 0; i < t_Landscape->gloveDevices.gloveCount; ++i) {
		const auto& t_Glove = t_Landscape->gloveDevices.gloves[i];
		const std::string t_State =
			std::to_string(static_cast<int>(t_Glove.side)) + ":" +
			std::to_string(static_cast<int>(t_Glove.pairedState)) + ":" +
			std::to_string(static_cast<int>(t_Glove.excluded)) + ":" +
			std::to_string(t_Glove.dongleID) + ":" +
			std::to_string(t_Glove.netDeviceID);
		if (s_LastLandscapeState[t_Glove.id] != t_State) {
			ClientLog::print(
				"MANUS glove landscape: id={}, side={}, paired_state={}, excluded={}, "
				"dongle_id={}, net_device_id={}",
				t_Glove.id,
				t_Glove.side == Side_Right ? "Right" :
					t_Glove.side == Side_Left ? "Left" : "Invalid",
				static_cast<int>(t_Glove.pairedState),
				t_Glove.excluded ? 1 : 0,
				t_Glove.dongleID,
				t_Glove.netDeviceID);
			s_LastLandscapeState[t_Glove.id] = t_State;
		}
	}
	s_Instance->m_LandscapeMutex.lock();
	if (s_Instance->m_NewLandscape != nullptr) delete s_Instance->m_NewLandscape;
	s_Instance->m_NewLandscape = t_Landscape;
	s_Instance->m_NewGestureLandscapeData.resize(t_Landscape->gestureCount);
	CoreSdk_GetGestureLandscapeData(s_Instance->m_NewGestureLandscapeData.data(), (uint32_t)s_Instance->m_NewGestureLandscapeData.size());
	s_Instance->m_LandscapeMutex.unlock();
}

std::string ManusDataPublisher::SideToString(Side p_Side){
    switch(p_Side){
        case Side_Left:
            return "Left";
        case Side_Right:
            return "Right";
        default:
            return "Invalid";
    }
}

std::string ManusDataPublisher::JointTypeToString(FingerJointType p_FingerJointType){
    switch(p_FingerJointType){
        case FingerJointType_Metacarpal:
            return "MCP";
        case FingerJointType_Proximal:
            return "PIP";
        case FingerJointType_Intermediate:
            return "IP";
        case FingerJointType_Distal:
            return "DIP";
        case FingerJointType_Tip:
            return "TIP";
        default:
            return "Invalid";
    }
}

std::string ManusDataPublisher::ChainTypeToString(ChainType p_ChainType){
    switch(p_ChainType){
        case ChainType_Arm:
            return "Arm";
        case ChainType_Leg:
            return "Leg";
        case ChainType_Neck:
            return "Neck";
        case ChainType_Spine:
            return "Spine";
        case ChainType_FingerThumb:
            return "Thumb";
        case ChainType_FingerIndex:
            return "Index";
        case ChainType_FingerMiddle:
            return "Middle";
        case ChainType_FingerRing:
            return "Ring";
        case ChainType_FingerPinky:
            return "Pinky";
        case ChainType_Pelvis:
            return "Pelvis";
        case ChainType_Head:
            return "Head";
        case ChainType_Shoulder:
            return "Shoulder";
        case ChainType_Hand:
            return "Hand";
        case ChainType_Foot:
            return "Foot";
        case ChainType_Toe:
            return "Toe";
        default:
            return "Invalid";
    }
}

/// @brief Auto-load calibration file
bool ManusDataPublisher::LoadCalibrationFile(uint32_t p_GloveId, Side p_Side)
{
    if (!m_LoadCalibration) {
        return true;
    }

    // Get calibration file path from ROS2 package directory
    std::string t_PackageShareDir;
    try {
        t_PackageShareDir = ament_index_cpp::get_package_share_directory("manus_ros2");
    } catch (const std::exception& e) {
        ClientLog::error("Failed to get package share directory: {}", e.what());
        return false;
    }

    // Prefer the explicit per-side ROS parameter. The package-local files are
    // retained only as a legacy fallback for direct publisher invocations.
    std::string t_CalibrationPath;
    if (p_Side == Side_Left) {
        t_CalibrationPath = m_LeftCalibrationPath.empty()
            ? t_PackageShareDir + "/calibration/LeftMetaglovePro.mcal"
            : m_LeftCalibrationPath;
    } else if (p_Side == Side_Right) {
        t_CalibrationPath = m_RightCalibrationPath.empty()
            ? t_PackageShareDir + "/calibration/RightMetaglovePro.mcal"
            : m_RightCalibrationPath;
    } else {
        ClientLog::error("Invalid Side value for calibration loading: {}", static_cast<int>(p_Side));
        return false;
    }

    // Check if file exists
    std::ifstream t_File(t_CalibrationPath, std::ios::binary);
    if (!t_File) {
        ClientLog::warn("Calibration file not found: {}", t_CalibrationPath);
        return false;
    }

    // Get file size (guard against tellg() failure which returns -1)
    t_File.seekg(0, std::ios::end);
    std::streampos t_FilePos = t_File.tellg();
    if (t_FilePos <= 0) {
        ClientLog::error("Failed to determine size of calibration file (or file empty): {}", t_CalibrationPath);
        return false;
    }
    int t_FileLength = static_cast<int>(t_FilePos);
    t_File.seekg(0, std::ios::beg);

    // Read calibration data
    std::vector<unsigned char> t_CalibrationData(t_FileLength);
    t_File.read(reinterpret_cast<char*>(t_CalibrationData.data()), t_FileLength);
    if (!t_File || t_File.gcount() != t_FileLength) {
        ClientLog::error("Failed to read calibration file: {} (expected {} bytes, got {})",
            t_CalibrationPath, t_FileLength, static_cast<int>(t_File.gcount()));
        return false;
    }
    t_File.close();

    // Apply calibration data
    SetGloveCalibrationReturnCode t_Result;
    CoreSdk_SetGloveCalibration(p_GloveId, t_CalibrationData.data(), t_FileLength, &t_Result);

    if (t_Result == SetGloveCalibrationReturnCode_Success) {
        ClientLog::print("Loaded glove calibration for {} glove (ID: {}) from {}",
            p_Side == Side_Left ? "Left" : "Right", p_GloveId, t_CalibrationPath);
        return true;
    } else {
        ClientLog::error("Failed to load calibration for glove ID: {}, error code: {}", p_GloveId, static_cast<int>(t_Result));
        return false;
    }
}

void ManusDataPublisher::PublishCalibrationStatus(const std::string& p_Status)
{
    if (!m_CalibrationStatusPublisher)
    {
        return;
    }
    std_msgs::msg::String t_Message;
    t_Message.data = p_Status;
    m_CalibrationStatusPublisher->publish(t_Message);
}

void ManusDataPublisher::PublishCalibrationGloves()
{
    uint32_t t_LeftID = 0;
    uint32_t t_RightID = 0;
    int t_LeftFamily = -1;
    int t_RightFamily = -1;
    {
        std::lock_guard<std::mutex> t_Lock(m_LandscapeMutex);
        if (m_Landscape != nullptr)
        {
            for (size_t i = 0; i < m_Landscape->gloveDevices.gloveCount; ++i)
            {
                const auto& t_Glove = m_Landscape->gloveDevices.gloves[i];
                if (t_Glove.side == Side_Left)
                {
                    t_LeftID = t_Glove.id;
                    t_LeftFamily = static_cast<int>(t_Glove.familyType);
                }
                else if (t_Glove.side == Side_Right)
                {
                    t_RightID = t_Glove.id;
                    t_RightFamily = static_cast<int>(t_Glove.familyType);
                }
            }
        }
    }
    PublishCalibrationStatus(
        "GLOVES\t" + std::to_string(t_LeftID) + "\t" + std::to_string(t_RightID) +
        "\t" + std::to_string(t_LeftFamily) + "\t" + std::to_string(t_RightFamily));
}

bool ManusDataPublisher::SaveGloveCalibration(uint32_t p_GloveID, Side p_Side, std::string& p_Path)
{
    uint32_t t_Size = 0;
    if (CoreSdk_GetGloveCalibrationSize(p_GloveID, &t_Size) != SDKReturnCode_Success || t_Size == 0)
    {
        return false;
    }

    std::vector<unsigned char> t_Data(t_Size);
    if (CoreSdk_GetGloveCalibration(t_Data.data(), t_Size) != SDKReturnCode_Success)
    {
        return false;
    }

    std::error_code t_Error;
    std::filesystem::create_directories(m_CalibrationOutputDir, t_Error);
    if (t_Error)
    {
        return false;
    }

    const char* t_Hand = p_Side == Side_Left ? "left" : "right";
    const auto t_Output = std::filesystem::path(m_CalibrationOutputDir) /
        (std::string("Calibration_") + t_Hand + ".mcal");
    std::ofstream t_File(t_Output, std::ios::binary);
    if (!t_File.write(reinterpret_cast<const char*>(t_Data.data()), static_cast<std::streamsize>(t_Data.size())))
    {
        return false;
    }
    p_Path = t_Output.string();
    return true;
}

void ManusDataPublisher::OnCalibrationCommand(const std_msgs::msg::String::SharedPtr msg)
{
    if (!msg)
    {
        return;
    }

    const std::string& t_Command = msg->data;
    if (t_Command == "status")
    {
        PublishCalibrationStatus("READY");
        PublishCalibrationGloves();
        return;
    }

    if (t_Command.rfind("start\t", 0) == 0)
    {
        if (m_CalibrationActive)
        {
            PublishCalibrationStatus("ERROR\t已有 MANUS 手套标定正在进行");
            return;
        }

        const std::string t_Hand = t_Command.substr(6);
        const Side t_Side = t_Hand == "left" ? Side_Left : t_Hand == "right" ? Side_Right : Side_Invalid;
        const GloveLandscapeData t_Glove = [&]() {
            std::lock_guard<std::mutex> t_Lock(m_LandscapeMutex);
            if (m_Landscape != nullptr)
            {
                for (size_t i = 0; i < m_Landscape->gloveDevices.gloveCount; ++i)
                {
                    if (m_Landscape->gloveDevices.gloves[i].side == t_Side)
                    {
                        return m_Landscape->gloveDevices.gloves[i];
                    }
                }
            }
            return GloveLandscapeData{};
        }();

        if (t_Side == Side_Invalid || t_Glove.id == 0)
        {
            PublishCalibrationStatus("ERROR\t所选 MANUS 手套未连接");
            return;
        }

        GloveCalibrationArgs t_Args{t_Glove.id};
        uint32_t t_StepCount = 0;
        bool t_Result = false;
        if (CoreSdk_GloveCalibrationGetNumberOfSteps(t_Args, &t_StepCount) != SDKReturnCode_Success ||
            t_StepCount == 0 ||
            CoreSdk_GloveCalibrationStart(t_Args, &t_Result) != SDKReturnCode_Success || !t_Result)
        {
            PublishCalibrationStatus("ERROR\tMANUS SDK 无法开始手套标定");
            return;
        }

        m_CalibrationGloveID = t_Glove.id;
        m_CalibrationSide = t_Side;
        m_CalibrationStep = 0;
        m_CalibrationStepCount = t_StepCount;
        m_CalibrationActive = true;
        m_CalibrationStepComplete = false;
        PublishCalibrationStatus(
            "STARTED\t" + t_Hand + "\t" + std::to_string(t_Glove.id) + "\t" +
            std::to_string(t_StepCount) + "\t" + std::to_string(static_cast<int>(t_Glove.familyType)));
    }
    else if (t_Command == "capture")
    {
        if (!m_CalibrationActive || m_CalibrationStepComplete)
        {
            PublishCalibrationStatus("ERROR\t当前 MANUS 标定步骤不可采集");
            return;
        }

        GloveCalibrationStepArgs t_Args{m_CalibrationGloveID, m_CalibrationStep};
        bool t_Result = false;
        PublishCalibrationStatus(
            "CAPTURING\t" + std::to_string(m_CalibrationStep) + "\t" +
            std::to_string(m_CalibrationStepCount));
        if (CoreSdk_GloveCalibrationStartStep(t_Args, &t_Result) != SDKReturnCode_Success || !t_Result)
        {
            PublishCalibrationStatus("ERROR\tMANUS SDK 当前步骤标定失败，可重新采集");
            return;
        }
        m_CalibrationStepComplete = true;
        PublishCalibrationStatus(
            "STEP_DONE\t" + std::to_string(m_CalibrationStep) + "\t" +
            std::to_string(m_CalibrationStepCount));
        return;
    }
    else if (t_Command == "next")
    {
        if (!m_CalibrationActive || !m_CalibrationStepComplete)
        {
            PublishCalibrationStatus("ERROR\t请先完成当前 MANUS 标定步骤");
            return;
        }

        if (m_CalibrationStep + 1 < m_CalibrationStepCount)
        {
            ++m_CalibrationStep;
            m_CalibrationStepComplete = false;
        }
        else
        {
            GloveCalibrationArgs t_Args{m_CalibrationGloveID};
            bool t_Result = false;
            if (CoreSdk_GloveCalibrationFinish(t_Args, &t_Result) != SDKReturnCode_Success || !t_Result)
            {
                PublishCalibrationStatus("ERROR\tMANUS SDK 无法完成手套标定");
                return;
            }

            std::string t_Path;
            if (!SaveGloveCalibration(m_CalibrationGloveID, m_CalibrationSide, t_Path))
            {
                m_CalibrationActive = false;
                m_CalibrationStepComplete = false;
                PublishCalibrationStatus("ERROR\t手套标定已完成，但 .mcal 文件保存失败");
                return;
            }
            m_CalibrationActive = false;
            m_CalibrationStepComplete = false;
            PublishCalibrationStatus("FINISHED\t" + SanitizeCalibrationStatusField(t_Path));
            return;
        }
    }
    else if (t_Command == "stop")
    {
        if (m_CalibrationActive)
        {
            GloveCalibrationArgs t_Args{m_CalibrationGloveID};
            bool t_Result = false;
            CoreSdk_GloveCalibrationStop(t_Args, &t_Result);
        }
        m_CalibrationActive = false;
        m_CalibrationStepComplete = false;
        PublishCalibrationStatus("STOPPED");
        return;
    }
    else
    {
        PublishCalibrationStatus("ERROR\t未知 MANUS 标定命令");
        return;
    }

    GloveCalibrationStepArgs t_StepArgs{m_CalibrationGloveID, m_CalibrationStep};
    GloveCalibrationStepData t_Data;
    GloveCalibrationStepData_Init(&t_Data);
    if (CoreSdk_GloveCalibrationGetStepData(t_StepArgs, &t_Data) != SDKReturnCode_Success)
    {
        PublishCalibrationStatus("ERROR\t无法读取 MANUS 标定步骤说明");
        return;
    }
    PublishCalibrationStatus(
        "STEP_READY\t" + std::to_string(m_CalibrationStep) + "\t" +
        std::to_string(m_CalibrationStepCount) + "\t" +
        SanitizeCalibrationStatusField(t_Data.title) + "\t" +
        SanitizeCalibrationStatusField(t_Data.description) + "\t" +
        std::to_string(t_Data.time));
}
