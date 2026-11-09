#ifndef _SDK_MINIMAL_CLIENT_HPP_
#define _SDK_MINIMAL_CLIENT_HPP_

#include "ClientPlatformSpecific.hpp"
#include "ManusSDK.h"
#include <mutex>
#include <vector>
#include <memory>
#include <deque>
#include <map>
#include <string>

#include "rclcpp/rclcpp.hpp"
#include "manus_ros2_msgs/msg/manus_glove.hpp"
#include "manus_ros2_msgs/msg/manus_raw_node.hpp"
#include "manus_ros2_msgs/msg/manus_vibration_command.hpp"
#include "std_msgs/msg/string.hpp"

/// @brief The type of connection to core.
enum class ConnectionType : int
{
    ConnectionType_Invalid = 0,
    ConnectionType_Integrated,
    ConnectionType_Local,
    ConnectionType_Remote,
    ClientState_MAX_CLIENT_STATE_SIZE
};

/// @brief Values that can be returned by this application.
enum class ClientReturnCode : int
{
    ClientReturnCode_Success = 0,
    ClientReturnCode_FailedPlatformSpecificInitialization,
    ClientReturnCode_FailedToResizeWindow,
    ClientReturnCode_FailedToInitialize,
    ClientReturnCode_FailedToFindHosts,
    ClientReturnCode_FailedToConnect,
    ClientReturnCode_UnrecognizedStateEncountered,
    ClientReturnCode_FailedToShutDownSDK,
    ClientReturnCode_FailedPlatformSpecificShutdown,
    ClientReturnCode_FailedToRestart,
    ClientReturnCode_FailedWrongTimeToGetData,

    ClientReturnCode_MAX_CLIENT_RETURN_CODE_SIZE
};

/// @brief Used to store the information about the skeleton data coming from the
/// estimation system in Core.
class ClientRawSkeleton
{
public:
    RawSkeletonInfo info;
    std::vector<SkeletonNode> nodes;
};

/// @brief Used to store all the skeleton data coming from the estimation system
/// in Core.
class ClientRawSkeletonCollection
{
public:
    std::vector<ClientRawSkeleton> skeletons;
};

struct GloveRawSkeletonData
{
    GloveRawSkeletonData() = default;

    rclcpp::Publisher<manus_ros2_msgs::msg::ManusGlove>::SharedPtr manusGlovesPub;
};

class ManusDataPublisher : public SDKClientPlatformSpecific, public rclcpp::Node
{
public:
    ManusDataPublisher();

    ~ManusDataPublisher();

    ClientReturnCode Initialize();

    ClientReturnCode InitializeSDK();

    ClientReturnCode ShutDown();

    ClientReturnCode RegisterAllCallbacks();

    static void OnRawSkeletonStreamCallback(
        const SkeletonStreamInfo *const p_RawSkeletonStreamInfo);

    static void OnRawDeviceDataStreamCallback(
        const RawDeviceDataInfo *const p_RawDeviceDataInfo);

    static void OnLandscapeCallback(
        const Landscape *const p_LandscapeStream);

    void PublishCallback();


protected:
    ClientReturnCode Connect();

    std::string SideToString(Side p_Side);

    std::string JointTypeToString(FingerJointType p_FingerJointType);

    std::string ChainTypeToString(ChainType p_ChainType);

    // Load the calibration selected by the ROS launch parameters.
    bool LoadCalibrationFile(uint32_t p_GloveId, Side p_Side);

    // Qt MANUS SDK glove-calibration protocol. This only writes SDK .mcal files.
    void OnCalibrationCommand(const std_msgs::msg::String::SharedPtr msg);
    void PublishCalibrationStatus(const std::string& p_Status);
    void PublishCalibrationGloves();
    bool SaveGloveCalibration(uint32_t p_GloveID, Side p_Side, std::string& p_Path);

    static ManusDataPublisher *s_Instance;

    // Calibration load status and paths. Empty paths preserve the legacy
    // package-local calibration fallback for standalone publisher use.
    bool m_LoadCalibration = true;
    std::string m_LeftCalibrationPath;
    std::string m_RightCalibrationPath;
    bool m_LeftCalibrationLoaded = false;
    bool m_RightCalibrationLoaded = false;

    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr m_CalibrationStatusPublisher;
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr m_CalibrationCommandSubscriber;
    std::string m_CalibrationOutputDir;
    uint32_t m_CalibrationGloveID = 0;
    uint32_t m_CalibrationStep = 0;
    uint32_t m_CalibrationStepCount = 0;
    Side m_CalibrationSide = Side_Invalid;
    bool m_CalibrationActive = false;
    bool m_CalibrationStepComplete = false;

    //Connection type in case of remote m_IP is used, if empty auto discovery is used
    ConnectionType m_ConnectionType = ConnectionType::ConnectionType_Integrated;
    std::string m_Ip = "";

    //Coordinate system settings
    bool m_WorldSpace = true;
    CoordinateSystemVUH m_CoordinateSystem = {AxisView::AxisView_XFromViewer, AxisPolarity::AxisPolarity_PositiveZ, Side::Side_Right, 1.0f};
    HandMotion m_HandMotion = HandMotion::HandMotion_None;

    std::map<uint32_t, rclcpp::Publisher<manus_ros2_msgs::msg::ManusGlove>::SharedPtr> m_GlovePublisher;

    // Each dynamically assigned MANUS topic gets a matching vibration input.
    // The callback captures the real SDK glove ID, not the topic index.
    std::map<uint32_t, rclcpp::Subscription<manus_ros2_msgs::msg::ManusVibrationCommand>::SharedPtr> m_VibrationSubscribers;
    std::mutex m_VibrationMutex;

    std::mutex m_RawSkeletonMutex;
    std::map<uint32_t, ClientRawSkeleton> m_GloveDataMap;
    NodeInfo* m_NodeInfo = nullptr;

    //Add raw sensor data
    std::mutex m_RawSensorDataMutex;
    std::map<uint32_t, RawDeviceData> m_RawSensorDataMap;

    //Landscape data
    std::mutex m_LandscapeMutex;
    Landscape* m_NewLandscape = nullptr;
    Landscape* m_Landscape = nullptr;
    std::vector<GestureLandscapeData> m_NewGestureLandscapeData;
    std::vector<GestureLandscapeData> m_GestureLandscapeData;

    // MANUS message publishers
    rclcpp::TimerBase::SharedPtr m_PublishTimer;

    std::map<uint32_t, int> m_PublishCountMap;
    std::map<uint32_t, std::chrono::steady_clock::time_point> m_LastMissingSkeletonLog;
    uint32_t m_LastRawSkeletonStreamCount = 0;
    std::chrono::steady_clock::time_point m_LastLogTime;
};

#endif
