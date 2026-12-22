import AnimatedImages from "@/components/ui/button";
import AnimatedSection from "@/components/ui/button";
import Forms from "@/components/ui/Forms";
import Navbar from "@/components/ui/Navbar";
import { RollingText } from "@animate-ui/react/primitives/texts/rolling";
import { ShimmeringText } from "@animate-ui/react/primitives/texts/shimmering";
import {
  TypingText,
  TypingTextCursor,
} from "@animate-ui/react/primitives/texts/typing";
import {
  CloudUpload,
  EqualApproximatelyIcon,
  Feather,
  Mail,
  Person,
  Phone,
  Upload,
} from "lucide-react";

const HomePages = () => {
  return (
    <div>
      <Navbar />
      <main className="relative flex h-auto w-full">
        <div className="w-full h-[800px] ">
          <div className="w-full h-60 flex flex-col items-center">
            <div className="px-4 flex justify-between items-center space-x-4 text-[12px] py-1 text-gray-500 border-[0.1px] border-gray-800/40  bg-gray-300/50 ">
              <ShimmeringText text="AI Crop Disease Detection & Smart Monitoring" />
              <div className="w-7  h-7 bg-black flex items-center justify-center">
                <Feather size={13} color="white"></Feather>
              </div>
            </div>
            <h1 className="text-gray-400 mt-5 text-3xl font-semibold">
              The Future of Farming Starts Here
            </h1>
            <TypingText
              className="text-black text-3xl font-semibold mt-3"
              text={[
                "From Field Data to Smarter Decisions.",
                "See More. Grow Smarter",
                "Your Crops. Your Data. Your Intelligence.",
              ]}
              loop
            >
              <TypingTextCursor />
            </TypingText>
            <p className="text-[12px] w-100 mt-4 text-center">
              Monitor crops, detect diseases early, and transform agricultural
              data into actionable insights with AI-powered precision farming.
            </p>
            <div className="w-100 h-14  mt-2 flex items-center justify-center">
              <button className="border px-4 border-gray-500/50 text-[14px] py-1">
                Get Started
              </button>
            </div>
          </div>
        </div>
        <div className="w-full h-auto absolute bottom-10 ">
          <div className="w-full h-auto flex items-center justify-center">
            <div className="w-200 h-50 isolate aspect-video w-96 rounded-xl bg-white/20 shadow-lg ring-1 ring-black/5   z-10 "></div>
          </div>
        </div>
        <AnimatedImages image={"/images/image.png"}></AnimatedImages>
      </main>
      <div className="w-full p-10 h-auto">
        <h1 className="text-xl font-semibold ">Upload Your Images</h1>
        <p className="text-sm w-130 mt-2 text-justify">
          Upload your crop images to start the analysis process. Agrivision will
          use AI-powered computer vision models to detect, classify, and analyze
          crop conditions, helping you monitor plant health and identify
          potential diseases
        </p>
        <div className="w-full h-100 space-x-2 border-gray-500/30 p-4 flex items-center border border-[0.1px] rounded-2xl  mt-10">
          <div className="w-100 min-w-100 h-full border border-[0.1px] flex items-center flex-col justify-center border-gray-500/30 rounded-2xl">
            <CloudUpload size={30} strokeWidth={1.5}></CloudUpload>
            <div className="w-full h-auto flex justify-center items-center space-x-1">
              {/** to upload your files to the backend */}
              <a href="" className="font-semibold text-[13px]">
                Click to Upload
              </a>
              <p className="text-[13px] font-light">or drag & drop</p>
            </div>
            <p className="text-sm text-gray-500">
              Docs,Csv,Xslc,Jpg,Png,Jpeg Up to 15mp
            </p>
          </div>
          <div className="w-full max-w-120 h-full flex flex-col space-y-2">
            <h1 className="font-medium text-[16px]">
              {" "}
              Informations personnelles
            </h1>
            <p className="text-sm text-muted-foreground">
              Renseignez vos informations personnelles afin de configurer votre
              profil et personnaliser votre expérience sur la plateforme.
            </p>
            <form className="flex flex-col space-y-2" action="">
              <div>
                <p className="text-[12px] text-gray-500 ml-1 mb-1 ">
                  Write your email
                </p>
                <div className="w-full h-10 border flex items-center px-2 border-gray-400/30 rounded-xl">
                  <Mail size={20} strokeWidth={1.5}></Mail>
                  <input
                    className="w-full focus:outline-0 outline-0 ring-0 text-[12px] px-2 h-full"
                    type="text"
                    placeholder="Write Your email"
                    name=""
                    id=""
                  />
                </div>
              </div>
              <div>
                <p className="text-[12px] mt-2 text-gray-500 ml-1 mb-1 ">
                  Write your First and Last Name
                </p>
                <div className="w-full h-10 border flex items-center px-2 border-gray-400/30 rounded-xl">
                  <Person size={20} strokeWidth={1.5}></Person>
                  <input
                    className="w-full focus:outline-0 outline-0 ring-0 text-[12px] px-2 h-full"
                    type="text"
                    placeholder="First & Last Name"
                    name=""
                    id=""
                  />
                </div>
              </div>
              <div>
                <p className="text-[12px] mt-2 text-gray-500 ml-1 mb-1 ">
                  Write your Phone number
                </p>
                <div className="w-full h-10 border flex items-center px-2 border-gray-400/30 rounded-xl">
                  <Phone size={20} strokeWidth={1.5}></Phone>
                  <input
                    className="w-full focus:outline-0 outline-0 ring-0 text-[12px] px-2 h-full"
                    type="phone"
                    placeholder="+212"
                    name=""
                    id=""
                  />
                </div>
              </div>
              <div>
                <button className="bg-black px-10 mt-2 font-medium text-white text-sm py-2 rounded-xl">
                  Sumbit
                </button>
              </div>
            </form>
          </div>
        </div>
      </div>
    </div>
  );
};

export default HomePages;
